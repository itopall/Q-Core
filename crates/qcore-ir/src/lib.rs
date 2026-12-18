//! Circuit IR: the instruction-set contract every Q-Core frontend compiles to.
//!
//! Qubit `q` is bit `q` of a basis-state index (little-endian, Qiskit ordering).

mod classical;
mod pauli;

pub use classical::{
    BinaryOp, ClassicalType, Env, EvalError, Expr, Target, UnaryOp, Value, Var, VarDecl,
};
pub use pauli::{sparse_label, Observable, PauliString};

use std::fmt;

/// Index of a qubit inside a circuit.
pub type Qubit = usize;
/// Index of a classical bit inside a circuit.
pub type Clbit = usize;

/// A rotation angle in radians: a fixed value, `coeff × params[index]` bound later, or
/// an affine function of a `for` loop's value bound per iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Angle {
    Value(f64),
    Param {
        index: usize,
        coeff: f64,
    },
    /// `offset + coeff × v`, `v` being the current value of the [`Op::For`] that encloses
    /// the gate `up` levels out (0 the innermost `For`; `While` bodies do not count).
    /// The run binds it each iteration (`docs/classical-extensions.md`, D1–D3); `push`
    /// refuses one with no `For` that far out.
    Loop {
        up: u8,
        coeff: f64,
        offset: f64,
    },
}

impl Angle {
    /// The parameter `params[index]` with coefficient 1.
    pub fn param(index: usize) -> Self {
        Angle::Param { index, coeff: 1.0 }
    }

    /// This angle multiplied by `k`.
    pub fn scaled(self, k: f64) -> Self {
        match self {
            Angle::Value(v) => Angle::Value(v * k),
            Angle::Param { index, coeff } => Angle::Param {
                index,
                coeff: coeff * k,
            },
            Angle::Loop { up, coeff, offset } => Angle::Loop {
                up,
                coeff: coeff * k,
                offset: offset * k,
            },
        }
    }

    /// `coeff × v` of the innermost enclosing `for` loop's value `v` (with `offset` 0).
    pub fn loop_var(coeff: f64) -> Self {
        Angle::Loop {
            up: 0,
            coeff,
            offset: 0.0,
        }
    }

    /// The numeric angle of an [`Angle::Loop`] for the loop value `value_of(up)`:
    /// `offset + coeff × v` with one multiply and one add (no fused multiply-add, so the
    /// value does not depend on the CPU). Other angles are returned unchanged.
    pub fn bind_loop(self, value_of: impl FnOnce(u8) -> i64) -> Angle {
        match self {
            Angle::Loop { up, coeff, offset } => {
                let product = coeff * value_of(up) as f64;
                Angle::Value(offset + product)
            }
            other => other,
        }
    }

    /// The numeric value, or `None` while the angle still depends on a parameter.
    pub fn value(self) -> Option<f64> {
        match self {
            Angle::Value(v) => Some(v),
            Angle::Param { .. } | Angle::Loop { .. } => None,
        }
    }

    fn is_finite(self) -> bool {
        match self {
            Angle::Value(v) => v.is_finite(),
            Angle::Param { coeff, .. } => coeff.is_finite(),
            Angle::Loop { coeff, offset, .. } => coeff.is_finite() && offset.is_finite(),
        }
    }

    fn param_index(self) -> Option<usize> {
        match self {
            Angle::Value(_) | Angle::Loop { .. } => None,
            Angle::Param { index, .. } => Some(index),
        }
    }

    /// Substitutes `params`; the caller has checked the length.
    fn bind(self, params: &[f64]) -> Angle {
        match self {
            Angle::Value(v) => Angle::Value(v),
            Angle::Param { index, coeff } => Angle::Value(coeff * params[index]),
            // Bound by the run, per iteration of its loop.
            loop_angle @ Angle::Loop { .. } => loop_angle,
        }
    }
}

impl From<f64> for Angle {
    fn from(v: f64) -> Self {
        Angle::Value(v)
    }
}

/// Single-qubit gates. Angles are in radians and follow Qiskit conventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    I,
    X,
    Y,
    Z,
    H,
    S,
    Sdg,
    T,
    Tdg,
    /// `exp(-i θ X / 2)`
    Rx(Angle),
    /// `exp(-i θ Y / 2)`
    Ry(Angle),
    /// `exp(-i θ Z / 2)`
    Rz(Angle),
    /// `diag(1, e^{iλ})`
    Phase(Angle),
}

impl Gate {
    /// The angle of a rotation or phase gate.
    pub fn angle(self) -> Option<Angle> {
        match self {
            Gate::Rx(a) | Gate::Ry(a) | Gate::Rz(a) | Gate::Phase(a) => Some(a),
            _ => None,
        }
    }

    fn with_angle(self, a: Angle) -> Gate {
        match self {
            Gate::Rx(_) => Gate::Rx(a),
            Gate::Ry(_) => Gate::Ry(a),
            Gate::Rz(_) => Gate::Rz(a),
            Gate::Phase(_) => Gate::Phase(a),
            other => other,
        }
    }
}

/// The unit of a [`Duration`]: OpenQASM 3's units. `Dt` is the backend's sample
/// time, which only a noise model knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    Dt,
    Ns,
    Us,
    Ms,
    S,
}

impl TimeUnit {
    /// The unit as OpenQASM 3 and Qiskit write it (`dt`, `ns`, `us`, `ms`, `s`).
    pub fn name(self) -> &'static str {
        match self {
            TimeUnit::Dt => "dt",
            TimeUnit::Ns => "ns",
            TimeUnit::Us => "us",
            TimeUnit::Ms => "ms",
            TimeUnit::S => "s",
        }
    }

    /// The unit named `name` (`µs` is accepted for `us`), or `None`.
    pub fn from_name(name: &str) -> Option<TimeUnit> {
        Some(match name {
            "dt" => TimeUnit::Dt,
            "ns" => TimeUnit::Ns,
            "us" | "µs" | "μs" => TimeUnit::Us,
            "ms" => TimeUnit::Ms,
            "s" => TimeUnit::S,
            _ => return None,
        })
    }

    /// Seconds per unit; `None` for `Dt`.
    pub fn seconds(self) -> Option<f64> {
        match self {
            TimeUnit::Dt => None,
            TimeUnit::Ns => Some(1e-9),
            TimeUnit::Us => Some(1e-6),
            TimeUnit::Ms => Some(1e-3),
            TimeUnit::S => Some(1.0),
        }
    }
}

/// How long a [`Op::Delay`] waits: a finite, non-negative `value` in `unit`, an integer
/// for `Dt` (as Qiskit's `Delay`). [`Circuit::push`] checks it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Duration {
    pub value: f64,
    pub unit: TimeUnit,
}

impl Duration {
    pub fn new(value: f64, unit: TimeUnit) -> Self {
        Self { value, unit }
    }

    /// True when the value is finite, non-negative and, for `Dt`, an integer.
    pub fn is_valid(&self) -> bool {
        self.value.is_finite()
            && self.value >= 0.0
            && (self.unit != TimeUnit::Dt || self.value.fract() == 0.0)
    }

    /// The duration in seconds, with `dt` seconds per sample for a `Dt` duration
    /// (`None` when the unit is `Dt` and `dt` is not given).
    pub fn seconds(&self, dt: Option<f64>) -> Option<f64> {
        let per_unit = self.unit.seconds().or(dt)?;
        Some(self.value * per_unit)
    }
}

/// Deepest nesting of [`Op::IfElse`] blocks [`Circuit::push`] accepts.
pub const MAX_NESTING: usize = 16;

/// A classical condition of an [`Op::IfElse`] or [`Op::While`].
///
/// [`Circuit::push`] checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Condition {
    /// True when `clbits[i]` equals bit `i` of `value` for every `i` (little-endian, as
    /// Qiskit compares a register with an integer). A single clbit is a register of
    /// length one.
    Register { clbits: Vec<Clbit>, value: u64 },
    /// True when the expression, of type `Bool`, is true (M15).
    Expr(Expr),
}

impl Condition {
    /// True when `clbit` holds `value`.
    pub fn bit(clbit: Clbit, value: bool) -> Self {
        Condition::Register {
            clbits: vec![clbit],
            value: u64::from(value),
        }
    }

    /// True when the register `clbits` (bit `i` of `value` is `clbits[i]`) equals `value`.
    pub fn register(clbits: Vec<Clbit>, value: u64) -> Self {
        Condition::Register { clbits, value }
    }

    /// True when `expr` (of type `Bool`) is true.
    pub fn expr(expr: Expr) -> Self {
        Condition::Expr(expr)
    }

    /// Evaluates the condition on `env` (every clbit and variable in range, as `push`
    /// checked).
    pub fn eval(&self, env: &Env<'_>) -> Result<bool, EvalError> {
        match self {
            Condition::Register { clbits, value } => Ok(clbits
                .iter()
                .enumerate()
                .all(|(i, &c)| env.register[c] == (value >> i & 1 == 1))),
            Condition::Expr(e) => e.eval(env).map(|v| v != 0),
        }
    }
}

/// The value of the register `clbits` (bit `i` is `register[clbits[i]]`), as a
/// [`Op::Switch`] reads it.
pub fn register_value(clbits: &[Clbit], register: &[bool]) -> u64 {
    clbits
        .iter()
        .enumerate()
        .fold(0, |v, (i, &c)| v | (u64::from(register[c]) << i))
}

/// The most iterations a [`LoopRange`] may have.
pub const MAX_FOR_ITERATIONS: u64 = 1 << 32;

/// A Python-style range for [`Op::For`]: `start`, `start + step`, … while below `stop`
/// (above it for a negative `step`). Kept as written, so an exporter can write back what
/// was parsed; only the number of iterations matters to execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopRange {
    pub start: i64,
    pub stop: i64,
    pub step: i64,
}

impl LoopRange {
    /// `start..stop` with step 1.
    pub fn new(start: i64, stop: i64) -> Self {
        Self {
            start,
            stop,
            step: 1,
        }
    }

    /// The number of values in the range (0 for an empty range or a zero step).
    pub fn len(&self) -> u64 {
        let (span, step) = match self.step {
            0 => return 0,
            s if s > 0 => (
                i128::from(self.stop) - i128::from(self.start),
                i128::from(s),
            ),
            s => (
                i128::from(self.start) - i128::from(self.stop),
                -i128::from(s),
            ),
        };
        if span <= 0 {
            return 0;
        }
        // `span` < 2^65 and `step` ≥ 1, so the quotient fits in a u64.
        u64::try_from((span + step - 1) / step).unwrap_or(u64::MAX)
    }

    /// True when the range has no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One case of an [`Op::Switch`]: `body` runs when the register value is in `values`.
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub values: Vec<u64>,
    pub body: Vec<Op>,
}

impl Case {
    pub fn new(values: Vec<u64>, body: Vec<Op>) -> Self {
        Self { values, body }
    }
}

/// One instruction of a circuit.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Gate {
        gate: Gate,
        target: Qubit,
    },
    Cx {
        control: Qubit,
        target: Qubit,
    },
    Cz {
        a: Qubit,
        b: Qubit,
    },
    Swap {
        a: Qubit,
        b: Qubit,
    },
    /// Multiplies the amplitude by `e^{iλ}` when every listed qubit is 1.
    /// Symmetric in its qubits: one qubit is `Phase`, two are `CPhase`, `λ = π` is a multi-controlled Z.
    Mcp {
        qubits: Vec<Qubit>,
        lambda: Angle,
    },
    Measure {
        qubit: Qubit,
        clbit: Clbit,
    },
    Reset {
        qubit: Qubit,
    },
    /// Waits for `duration` on `qubit`: the identity on every backend; a noise model can
    /// attach errors to it (by the name `delay`, or relaxation over its duration).
    Delay {
        qubit: Qubit,
        duration: Duration,
    },
    Barrier,
    /// Runs `then_ops` when `condition` holds on the classical register at this point,
    /// else `else_ops` (either may be empty). Bodies may hold any op, nested blocks
    /// included, up to [`MAX_NESTING`] levels.
    IfElse {
        condition: Condition,
        then_ops: Vec<Op>,
        else_ops: Vec<Op>,
    },
    /// Runs `body` while `condition` holds, checking it before every iteration. A run
    /// fails when one entry iterates more than the simulator's `max_while_iterations`.
    While {
        condition: Condition,
        body: Vec<Op>,
    },
    /// Runs `body` once per value of `range`; a gate angle in `body` reads the value as
    /// an [`Angle::Loop`].
    For {
        range: LoopRange,
        body: Vec<Op>,
    },
    /// Reads `value` (a register, bit `i` being `clbits[i]`, or an expression) and runs
    /// the first case that lists it, else `default` (either may be empty).
    Switch {
        value: Value,
        cases: Vec<Case>,
        default: Vec<Op>,
    },
    /// Evaluates `value` and writes it to `target` (M15). A classical step: it draws no
    /// random number and applies no gate error. `push` checks that the value needs no
    /// cast to fit the target.
    Store {
        target: Target,
        value: Expr,
    },
    /// Leaves the innermost [`Op::While`] or [`Op::For`]; valid only inside one.
    Break,
    /// Ends the current iteration of the innermost loop (a `While` checks its condition
    /// next, a `For` moves to its next value); valid only inside one.
    Continue,
}

impl Op {
    /// The bodies of a block op, in program order (then before else, cases before
    /// default); empty for every other op.
    pub fn bodies(&self) -> Vec<&[Op]> {
        match self {
            Op::IfElse {
                then_ops, else_ops, ..
            } => vec![then_ops, else_ops],
            Op::While { body, .. } | Op::For { body, .. } => vec![body],
            Op::Switch { cases, default, .. } => cases
                .iter()
                .map(|c| c.body.as_slice())
                .chain(std::iter::once(default.as_slice()))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// True for the ops that hold bodies: `IfElse`, `While`, `For`, `Switch`.
    pub fn is_block(&self) -> bool {
        matches!(
            self,
            Op::IfElse { .. } | Op::While { .. } | Op::For { .. } | Op::Switch { .. }
        )
    }

    /// True for every op that makes a run follow the classical state: a block
    /// ([`Op::is_block`]), a loop jump (`Break`, `Continue`, which a
    /// [`Circuit::loop_body`] may hold at its top level) or a [`Op::Store`]. Fast paths
    /// that sample terminal measurements are off for a circuit with one.
    pub fn is_control_flow(&self) -> bool {
        self.is_block() || matches!(self, Op::Break | Op::Continue | Op::Store { .. })
    }

    /// Qubits this operation acts on.
    /// For a block op, the sorted union of its bodies' qubits.
    pub fn qubits(&self) -> Vec<Qubit> {
        match *self {
            Op::IfElse { .. } | Op::While { .. } | Op::For { .. } | Op::Switch { .. } => {
                let mut qubits: Vec<Qubit> = self
                    .bodies()
                    .into_iter()
                    .flatten()
                    .flat_map(Op::qubits)
                    .collect();
                qubits.sort_unstable();
                qubits.dedup();
                qubits
            }
            Op::Break | Op::Continue | Op::Store { .. } => Vec::new(),
            Op::Mcp { ref qubits, .. } => qubits.clone(),
            Op::Gate { target, .. } => vec![target],
            Op::Cx { control, target } => vec![control, target],
            Op::Cz { a, b } | Op::Swap { a, b } => vec![a, b],
            Op::Measure { qubit, .. } | Op::Reset { qubit } | Op::Delay { qubit, .. } => {
                vec![qubit]
            }
            Op::Barrier => Vec::new(),
        }
    }

    /// True for operations that are not unitary (measure, reset, store) and for control
    /// flow (block ops and loop jumps), which reads the classical register.
    pub fn is_non_unitary(&self) -> bool {
        matches!(
            self,
            Op::Measure { .. } | Op::Reset { .. } | Op::Store { .. } | Op::Break | Op::Continue
        ) || self.is_block()
    }

    /// Calls `f` on this op and, for a block op, on every op of its bodies (in the order
    /// of [`Op::bodies`]), depth first.
    pub fn visit(&self, f: &mut dyn FnMut(&Op)) {
        f(self);
        for body in self.bodies() {
            for op in body {
                op.visit(f);
            }
        }
    }

    /// This op with an [`Angle::Loop`] bound to the loop value `value` (whatever its
    /// `up`: the caller picked `value` for it); any other op is returned unchanged.
    pub fn bind_loop_angle(&self, value: i64) -> Op {
        let bind = |a: Angle| a.bind_loop(|_| value);
        match *self {
            Op::Gate { gate, target } => Op::Gate {
                gate: gate.angle().map_or(gate, |a| gate.with_angle(bind(a))),
                target,
            },
            Op::Mcp { lambda, ref qubits } => Op::Mcp {
                lambda: bind(lambda),
                qubits: qubits.clone(),
            },
            ref other => other.clone(),
        }
    }

    /// The angle this operation carries, if any.
    pub fn angle(&self) -> Option<Angle> {
        match *self {
            Op::Gate { gate, .. } => gate.angle(),
            Op::Mcp { lambda, .. } => Some(lambda),
            _ => None,
        }
    }
}

/// Errors raised while building a circuit or an observable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrError {
    QubitOutOfRange {
        qubit: Qubit,
        num_qubits: usize,
    },
    ClbitOutOfRange {
        clbit: Clbit,
        num_clbits: usize,
    },
    DuplicateQubit {
        qubit: Qubit,
    },
    NonFiniteAngle,
    EmptyQubitList,
    /// `bind` got a different number of values than the circuit has parameters.
    ParamCountMismatch {
        expected: usize,
        got: usize,
    },
    /// A Pauli label contains a character other than I, X, Y, Z.
    InvalidPauliLabel {
        label: String,
    },
    /// A Pauli term has a different qubit count than its observable.
    PauliSizeMismatch {
        expected: usize,
        got: usize,
    },
    /// A sparse Pauli term has a different number of letters than qubits.
    SparsePauliLengthMismatch {
        letters: usize,
        qubits: usize,
    },
    /// A sparse Pauli term lists a qubit twice.
    DuplicatePauliQubit {
        qubit: usize,
    },
    /// Pauli strings are stored as 64-bit masks.
    TooManyPauliQubits {
        num_qubits: usize,
    },
    NonFiniteCoefficient,
    EmptyObservable,
    /// A delay's duration is negative, not finite, or a non-integer number of `dt`.
    InvalidDuration,
    /// A condition lists no clbit.
    EmptyCondition,
    /// A condition lists more than 64 clbits.
    ConditionTooWide {
        len: usize,
    },
    /// A condition lists a clbit twice.
    DuplicateClbit {
        clbit: Clbit,
    },
    /// A condition's value has a bit set at or above its number of clbits.
    ConditionValueOutOfRange {
        value: u64,
        len: usize,
    },
    /// Block ops nest deeper than [`MAX_NESTING`].
    NestingTooDeep,
    /// A [`LoopRange`] has step 0.
    ZeroStep,
    /// A [`LoopRange`] has more than [`MAX_FOR_ITERATIONS`] values.
    TooManyIterations {
        len: u64,
    },
    /// A switch lists the same value in two cases (or twice in one).
    DuplicateCaseValue {
        value: u64,
    },
    /// A switch case value has a bit set at or above its number of clbits.
    CaseValueOutOfRange {
        value: u64,
        len: usize,
    },
    /// A `Break` or `Continue` outside every loop body.
    JumpOutsideLoop,
    /// An [`Angle::Loop`] names the `For` `up` levels out, and fewer `For` loops enclose
    /// the gate.
    LoopVarOutOfScope {
        up: u8,
    },
    /// An expression names a variable the circuit has not declared.
    UnknownVar {
        var: u32,
    },
    /// A variable name is declared twice.
    DuplicateVar {
        name: String,
    },
    /// A variable's initial value does not fit its type (or is a NaN `Float`), or its
    /// type is not valid.
    InitOutOfRange {
        name: String,
        init: u64,
    },
    /// An expression is refused by the typing rules (the message says why).
    ExprType(String),
    /// A `Store` value does not fit the target's type without a cast, or an `if` /
    /// `while` condition is not a `Bool`.
    StoreType(String),
    /// A literal `Index` reaches at or past the width of the value it indexes.
    IndexOutOfRange {
        index: u64,
        width: u8,
    },
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range for {num_qubits} qubits")
            }
            IrError::ClbitOutOfRange { clbit, num_clbits } => {
                write!(f, "clbit {clbit} out of range for {num_clbits} clbits")
            }
            IrError::DuplicateQubit { qubit } => {
                write!(f, "qubit {qubit} used twice in one operation")
            }
            IrError::NonFiniteAngle => write!(f, "gate angle must be finite"),
            IrError::EmptyQubitList => write!(f, "operation needs at least one qubit"),
            IrError::ParamCountMismatch { expected, got } => {
                write!(f, "circuit has {expected} parameters, got {got} values")
            }
            IrError::InvalidPauliLabel { label } => {
                write!(f, "Pauli label {label:?} may only contain I, X, Y, Z")
            }
            IrError::PauliSizeMismatch { expected, got } => {
                write!(f, "Pauli term has {got} qubits, observable has {expected}")
            }
            IrError::SparsePauliLengthMismatch { letters, qubits } => write!(
                f,
                "sparse Pauli term has {letters} letters but {qubits} qubits"
            ),
            IrError::DuplicatePauliQubit { qubit } => {
                write!(f, "qubit {qubit} appears twice in a sparse Pauli term")
            }
            IrError::TooManyPauliQubits { num_qubits } => {
                write!(
                    f,
                    "Pauli strings support at most 64 qubits, got {num_qubits}"
                )
            }
            IrError::NonFiniteCoefficient => write!(f, "observable coefficient must be finite"),
            IrError::EmptyObservable => write!(f, "observable needs at least one term"),
            IrError::InvalidDuration => write!(
                f,
                "delay duration must be finite and non-negative, and an integer in dt"
            ),
            IrError::EmptyCondition => write!(f, "condition needs at least one clbit"),
            IrError::ConditionTooWide { len } => {
                write!(f, "condition supports at most 64 clbits, got {len}")
            }
            IrError::DuplicateClbit { clbit } => {
                write!(f, "clbit {clbit} used twice in one condition")
            }
            IrError::ConditionValueOutOfRange { value, len } => {
                write!(f, "condition value {value} does not fit in {len} clbits")
            }
            IrError::NestingTooDeep => {
                write!(f, "block ops nest deeper than {MAX_NESTING} levels")
            }
            IrError::ZeroStep => write!(f, "a for-loop range needs a non-zero step"),
            IrError::TooManyIterations { len } => write!(
                f,
                "a for-loop range supports at most {MAX_FOR_ITERATIONS} values, got {len}"
            ),
            IrError::DuplicateCaseValue { value } => {
                write!(f, "switch value {value} listed in more than one case")
            }
            IrError::CaseValueOutOfRange { value, len } => {
                write!(f, "switch value {value} does not fit in {len} clbits")
            }
            IrError::JumpOutsideLoop => {
                write!(f, "break and continue are only valid inside a loop body")
            }
            IrError::LoopVarOutOfScope { up } => write!(
                f,
                "a loop angle names the for loop {up} level(s) out, but fewer enclose the gate"
            ),
            IrError::UnknownVar { var } => write!(f, "variable {var} is not declared"),
            IrError::DuplicateVar { name } => write!(f, "variable {name:?} is declared twice"),
            IrError::InitOutOfRange { name, init } => {
                write!(
                    f,
                    "initial value {init} of variable {name:?} does not fit its type"
                )
            }
            IrError::ExprType(message) => write!(f, "expression type error: {message}"),
            IrError::StoreType(message) => write!(f, "type error: {message}"),
            IrError::IndexOutOfRange { index, width } => {
                write!(f, "index {index} out of range for {width} bits")
            }
        }
    }
}

impl std::error::Error for IrError {}

/// A validated sequence of operations on `num_qubits` qubits and `num_clbits` classical bits.
///
/// Angles may reference parameters `0..num_params()`; [`Circuit::bind`] substitutes them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    num_qubits: usize,
    num_clbits: usize,
    num_params: usize,
    ops: Vec<Op>,
    vars: Vec<VarDecl>,
    /// A loop body built on its own: `Break` / `Continue` are accepted at the top level.
    loop_body: bool,
}

impl Circuit {
    pub fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            num_qubits,
            num_clbits,
            num_params: 0,
            ops: Vec::new(),
            vars: Vec::new(),
            loop_body: false,
        }
    }

    /// An empty circuit meant as the body of a `while` or `for`, built before the loop
    /// that holds it: its top level counts as inside a loop, so `Break` and `Continue`
    /// are accepted there. Its ops are checked again when they go into a loop of
    /// another circuit; run on its own, a top-level jump fails the run.
    pub fn loop_body(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            loop_body: true,
            ..Self::new(num_qubits, num_clbits)
        }
    }

    /// An empty circuit with this one's qubit and clbit counts and variables that accepts
    /// the same ops (a loop body stays a loop body).
    pub fn empty_like(&self) -> Self {
        Self {
            vars: self.vars.clone(),
            loop_body: self.loop_body,
            ..Self::new(self.num_qubits, self.num_clbits)
        }
    }

    /// True for a circuit made by [`Circuit::loop_body`].
    pub fn is_loop_body(&self) -> bool {
        self.loop_body
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn num_clbits(&self) -> usize {
        self.num_clbits
    }

    /// One more than the largest parameter index used, or 0 for a fully numeric circuit.
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// The declared variables, [`Var`] `i` being `vars()[i]`.
    pub fn vars(&self) -> &[VarDecl] {
        &self.vars
    }

    /// Declares a variable of type `ty` that holds `init` when a run starts. Names are
    /// distinct; a variable belongs to the whole circuit, not to a block. Declare it
    /// before building the ops that use it.
    pub fn declare_var(
        &mut self,
        name: impl Into<String>,
        ty: ClassicalType,
        init: u64,
    ) -> Result<Var, IrError> {
        let name = name.into();
        let nan = ty == ClassicalType::Float && f64::from_bits(init).is_nan();
        if !ty.is_valid() || !ty.fits(init) || nan {
            return Err(IrError::InitOutOfRange { name, init });
        }
        if self.vars.iter().any(|d| d.name == name) {
            return Err(IrError::DuplicateVar { name });
        }
        let var = Var(self.vars.len() as u32);
        self.vars.push(VarDecl { name, ty, init });
        Ok(var)
    }

    /// Declares a `Float` variable holding `init` (any value but NaN) when a run starts; the same as
    /// `declare_var(name, ClassicalType::Float, init.to_bits())`.
    pub fn declare_float_var(
        &mut self,
        name: impl Into<String>,
        init: f64,
    ) -> Result<Var, IrError> {
        self.declare_var(name, ClassicalType::Float, init.to_bits())
    }

    /// True when the circuit contains a measurement, reset or conditional block.
    pub fn has_non_unitary(&self) -> bool {
        self.ops.iter().any(Op::is_non_unitary)
    }

    /// True when the circuit contains control flow: an [`Op::IfElse`], [`Op::While`],
    /// [`Op::For`] or [`Op::Switch`] (loop jumps only occur inside them), or an
    /// [`Op::Store`], which reads the classical register as a condition does.
    pub fn has_conditions(&self) -> bool {
        self.ops
            .iter()
            .any(|op| op.is_block() || matches!(op, Op::Store { .. }))
    }

    /// True when the circuit contains an [`Op::While`] or [`Op::For`] at any depth: the
    /// ops a loop runs, and how often, are known only while it runs (a `For` can leave
    /// early with `Break`).
    pub fn has_loops(&self) -> bool {
        let mut found = false;
        self.visit_ops(&mut |op| found |= matches!(op, Op::While { .. } | Op::For { .. }));
        found
    }

    /// Calls `f` on every op, the ops inside block ops included (see [`Op::visit`]).
    pub fn visit_ops(&self, f: &mut dyn FnMut(&Op)) {
        for op in &self.ops {
            op.visit(f);
        }
    }

    /// Validates `op` against this circuit's sizes, then appends it. The ops in the
    /// bodies of a block op are validated by the same rules, recursively.
    pub fn push(&mut self, op: Op) -> Result<&mut Self, IrError> {
        // The top level of a loop body sits in a loop not yet known: any number of `For`
        // loops may enclose it, and its ops are checked again when the loop takes them.
        let fors = if self.loop_body { usize::MAX } else { 0 };
        let num_params = self.check(&op, 0, self.loop_body, fors)?;
        self.num_params = self.num_params.max(num_params);
        self.ops.push(op);
        Ok(self)
    }

    /// Checks `op` at nesting `depth`, `in_loop` when a `While` or `For` body encloses
    /// it and `fors` `For` bodies enclose it; returns the number of parameters it needs.
    fn check(&self, op: &Op, depth: usize, in_loop: bool, fors: usize) -> Result<usize, IrError> {
        match op {
            Op::Break | Op::Continue if !in_loop => return Err(IrError::JumpOutsideLoop),
            Op::Break | Op::Continue => return Ok(0),
            Op::Store { target, value } => {
                self.check_store(target, value)?;
                return Ok(0);
            }
            _ if !op.is_block() => return self.check_simple(op, fors),
            _ => {}
        }
        if depth >= MAX_NESTING {
            return Err(IrError::NestingTooDeep);
        }
        let mut body_in_loop = in_loop;
        let mut body_fors = fors;
        match op {
            Op::IfElse { condition, .. } => self.check_condition(condition)?,
            Op::While { condition, .. } => {
                self.check_condition(condition)?;
                body_in_loop = true;
            }
            Op::For { range, .. } => {
                if range.step == 0 {
                    return Err(IrError::ZeroStep);
                }
                let len = range.len();
                if len > MAX_FOR_ITERATIONS {
                    return Err(IrError::TooManyIterations { len });
                }
                body_in_loop = true;
                body_fors = fors.saturating_add(1);
            }
            Op::Switch { value, cases, .. } => self.check_switch(value, cases)?,
            _ => unreachable!("is_block covers exactly the four block ops"),
        }
        let mut num_params = 0;
        for body in op.bodies() {
            for body_op in body {
                num_params =
                    num_params.max(self.check(body_op, depth + 1, body_in_loop, body_fors)?);
            }
        }
        Ok(num_params)
    }

    fn check_switch(&self, value: &Value, cases: &[Case]) -> Result<(), IrError> {
        let len = value.width(self.num_clbits, &self.vars)? as usize;
        let mut seen = std::collections::BTreeSet::new();
        for &v in cases.iter().flat_map(|c| &c.values) {
            if len < 64 && v >> len != 0 {
                return Err(IrError::CaseValueOutOfRange { value: v, len });
            }
            if !seen.insert(v) {
                return Err(IrError::DuplicateCaseValue { value: v });
            }
        }
        Ok(())
    }

    fn check_store(&self, target: &Target, value: &Expr) -> Result<(), IrError> {
        let to = target.ty(self.num_clbits, &self.vars)?;
        let from = value.ty(self.num_clbits, &self.vars)?;
        if !classical::store_accepts(to, from) {
            return Err(IrError::StoreType(format!(
                "a {from} value does not fit a {to} target without a cast"
            )));
        }
        Ok(())
    }

    /// Checks an op that is neither a block nor a jump.
    fn check_simple(&self, op: &Op, fors: usize) -> Result<usize, IrError> {
        let qubits = op.qubits();
        for (i, &q) in qubits.iter().enumerate() {
            if q >= self.num_qubits {
                return Err(IrError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
            if qubits[..i].contains(&q) {
                return Err(IrError::DuplicateQubit { qubit: q });
            }
        }
        match *op {
            Op::Mcp { ref qubits, .. } if qubits.is_empty() => return Err(IrError::EmptyQubitList),
            Op::Measure { clbit, .. } if clbit >= self.num_clbits => {
                return Err(IrError::ClbitOutOfRange {
                    clbit,
                    num_clbits: self.num_clbits,
                });
            }
            Op::Delay { duration, .. } if !duration.is_valid() => {
                return Err(IrError::InvalidDuration)
            }
            _ => {}
        }
        let mut num_params = 0;
        if let Some(angle) = op.angle() {
            if !angle.is_finite() {
                return Err(IrError::NonFiniteAngle);
            }
            if let Angle::Loop { up, .. } = angle {
                if usize::from(up) >= fors {
                    return Err(IrError::LoopVarOutOfScope { up });
                }
            }
            if let Some(index) = angle.param_index() {
                num_params = index + 1;
            }
        }
        Ok(num_params)
    }

    fn check_condition(&self, condition: &Condition) -> Result<(), IrError> {
        match condition {
            Condition::Register { clbits, value } => {
                classical::check_clbits(clbits, self.num_clbits)?;
                let len = clbits.len();
                if len < 64 && value >> len != 0 {
                    return Err(IrError::ConditionValueOutOfRange { value: *value, len });
                }
                Ok(())
            }
            Condition::Expr(e) => match e.ty(self.num_clbits, &self.vars)? {
                ClassicalType::Bool => Ok(()),
                ty => Err(IrError::StoreType(format!(
                    "a condition must be a bool, got {ty} (cast it explicitly)"
                ))),
            },
        }
    }

    /// A copy with every parameter replaced by `values[index]`; the result has no parameters.
    pub fn bind(&self, values: &[f64]) -> Result<Circuit, IrError> {
        if values.len() != self.num_params {
            return Err(IrError::ParamCountMismatch {
                expected: self.num_params,
                got: values.len(),
            });
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(IrError::NonFiniteAngle);
        }
        Ok(Circuit {
            num_qubits: self.num_qubits,
            num_clbits: self.num_clbits,
            num_params: 0,
            ops: self.ops.iter().map(|op| bind_op(op, values)).collect(),
            vars: self.vars.clone(),
            loop_body: self.loop_body,
        })
    }

    pub fn gate(&mut self, gate: Gate, target: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Gate { gate, target })
    }

    /// The identity on `q`: it changes no state, but a noise rule on `"id"` strikes it.
    pub fn id(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::I, q)
    }

    pub fn x(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::X, q)
    }

    pub fn y(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Y, q)
    }

    pub fn z(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Z, q)
    }

    pub fn h(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::H, q)
    }

    pub fn s(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::S, q)
    }

    pub fn t(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::T, q)
    }

    pub fn rx(&mut self, theta: impl Into<Angle>, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Rx(theta.into()), q)
    }

    pub fn ry(&mut self, theta: impl Into<Angle>, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Ry(theta.into()), q)
    }

    pub fn rz(&mut self, theta: impl Into<Angle>, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Rz(theta.into()), q)
    }

    pub fn p(&mut self, lambda: impl Into<Angle>, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Phase(lambda.into()), q)
    }

    pub fn cx(&mut self, control: Qubit, target: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Cx { control, target })
    }

    pub fn cz(&mut self, a: Qubit, b: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Cz { a, b })
    }

    pub fn swap(&mut self, a: Qubit, b: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Swap { a, b })
    }

    /// `exp(-i θ/2 Z⊗Z)` on `a`, `b`, as CX · Rz(θ) · CX.
    pub fn rzz(
        &mut self,
        theta: impl Into<Angle>,
        a: Qubit,
        b: Qubit,
    ) -> Result<&mut Self, IrError> {
        self.cx(a, b)?.rz(theta, b)?.cx(a, b)
    }

    /// Controlled phase `diag(1, 1, 1, e^{iλ})` on `a`, `b`.
    pub fn cp(
        &mut self,
        lambda: impl Into<Angle>,
        a: Qubit,
        b: Qubit,
    ) -> Result<&mut Self, IrError> {
        self.mcp(lambda, &[a, b])
    }

    /// Phase `e^{iλ}` on the state where all `qubits` are 1.
    pub fn mcp(
        &mut self,
        lambda: impl Into<Angle>,
        qubits: &[Qubit],
    ) -> Result<&mut Self, IrError> {
        self.push(Op::Mcp {
            qubits: qubits.to_vec(),
            lambda: lambda.into(),
        })
    }

    /// Multi-controlled Z: flips the sign of the state where all `qubits` are 1.
    pub fn mcz(&mut self, qubits: &[Qubit]) -> Result<&mut Self, IrError> {
        self.mcp(std::f64::consts::PI, qubits)
    }

    pub fn measure(&mut self, qubit: Qubit, clbit: Clbit) -> Result<&mut Self, IrError> {
        self.push(Op::Measure { qubit, clbit })
    }

    pub fn reset(&mut self, qubit: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Reset { qubit })
    }

    /// Waits `value` `unit`s on `qubit` (see [`Op::Delay`]).
    pub fn delay(
        &mut self,
        value: f64,
        unit: TimeUnit,
        qubit: Qubit,
    ) -> Result<&mut Self, IrError> {
        self.push(Op::Delay {
            qubit,
            duration: Duration::new(value, unit),
        })
    }

    pub fn barrier(&mut self) -> Result<&mut Self, IrError> {
        self.push(Op::Barrier)
    }

    /// Runs `then_ops` when `condition` holds, else `else_ops` (see [`Op::IfElse`]).
    pub fn if_else(
        &mut self,
        condition: Condition,
        then_ops: Vec<Op>,
        else_ops: Vec<Op>,
    ) -> Result<&mut Self, IrError> {
        self.push(Op::IfElse {
            condition,
            then_ops,
            else_ops,
        })
    }

    /// Runs `body` while `condition` holds (see [`Op::While`]).
    pub fn while_loop(
        &mut self,
        condition: Condition,
        body: Vec<Op>,
    ) -> Result<&mut Self, IrError> {
        self.push(Op::While { condition, body })
    }

    /// Runs `body` once per value of `range` (see [`Op::For`]).
    pub fn for_loop(&mut self, range: LoopRange, body: Vec<Op>) -> Result<&mut Self, IrError> {
        self.push(Op::For { range, body })
    }

    /// Runs the case whose values hold the register `clbits`, else `default` (see
    /// [`Op::Switch`]).
    pub fn switch(
        &mut self,
        clbits: Vec<Clbit>,
        cases: Vec<Case>,
        default: Vec<Op>,
    ) -> Result<&mut Self, IrError> {
        self.switch_on(Value::Register(clbits), cases, default)
    }

    /// Runs the case that lists `value`, a register or an expression, else `default`
    /// (see [`Op::Switch`]).
    pub fn switch_on(
        &mut self,
        value: Value,
        cases: Vec<Case>,
        default: Vec<Op>,
    ) -> Result<&mut Self, IrError> {
        self.push(Op::Switch {
            value,
            cases,
            default,
        })
    }

    /// Evaluates `value` and writes it to `target` (see [`Op::Store`]).
    pub fn store(&mut self, target: Target, value: Expr) -> Result<&mut Self, IrError> {
        self.push(Op::Store { target, value })
    }

    /// Measures qubit `i` into clbit `i` for every qubit.
    pub fn measure_all(&mut self) -> Result<&mut Self, IrError> {
        for q in 0..self.num_qubits {
            self.measure(q, q)?;
        }
        Ok(self)
    }
}

/// The ops of `body` bound.
fn bind_body(body: &[Op], values: &[f64]) -> Vec<Op> {
    body.iter().map(|op| bind_op(op, values)).collect()
}

/// `op` with every parameter replaced by `values[index]` (inside block ops too).
fn bind_op(op: &Op, values: &[f64]) -> Op {
    match *op {
        Op::Gate { gate, target } => Op::Gate {
            gate: gate
                .angle()
                .map_or(gate, |a| gate.with_angle(a.bind(values))),
            target,
        },
        Op::Mcp { ref qubits, lambda } => Op::Mcp {
            qubits: qubits.clone(),
            lambda: lambda.bind(values),
        },
        Op::IfElse {
            ref condition,
            ref then_ops,
            ref else_ops,
        } => Op::IfElse {
            condition: condition.clone(),
            then_ops: bind_body(then_ops, values),
            else_ops: bind_body(else_ops, values),
        },
        Op::While {
            ref condition,
            ref body,
        } => Op::While {
            condition: condition.clone(),
            body: bind_body(body, values),
        },
        Op::For { range, ref body } => Op::For {
            range,
            body: bind_body(body, values),
        },
        Op::Switch {
            ref value,
            ref cases,
            ref default,
        } => Op::Switch {
            value: value.clone(),
            cases: cases
                .iter()
                .map(|c| Case::new(c.values.clone(), bind_body(&c.body, values)))
                .collect(),
            default: bind_body(default, values),
        },
        ref other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    fn holds(condition: &Condition, register: &[bool]) -> bool {
        condition.eval(&Env::register_only(register)).unwrap()
    }

    use super::*;

    #[test]
    fn builder_chains_and_records_ops() {
        let mut c = Circuit::new(2, 2);
        c.h(0).unwrap().cx(0, 1).unwrap().measure_all().unwrap();
        assert_eq!(c.ops().len(), 4);
        assert!(c.has_non_unitary());
    }

    #[test]
    fn rejects_out_of_range_qubit() {
        let mut c = Circuit::new(2, 0);
        assert_eq!(
            c.x(2).unwrap_err(),
            IrError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            }
        );
        assert!(c.ops().is_empty());
    }

    #[test]
    fn rejects_out_of_range_clbit() {
        let mut c = Circuit::new(1, 0);
        assert!(matches!(
            c.measure(0, 0),
            Err(IrError::ClbitOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_qubit() {
        let mut c = Circuit::new(2, 0);
        assert_eq!(
            c.cx(1, 1).unwrap_err(),
            IrError::DuplicateQubit { qubit: 1 }
        );
    }

    #[test]
    fn rejects_non_finite_angle() {
        let mut c = Circuit::new(1, 0);
        assert_eq!(c.rz(f64::NAN, 0).unwrap_err(), IrError::NonFiniteAngle);
        assert_eq!(
            c.rz(Angle::param(0).scaled(f64::INFINITY), 0).unwrap_err(),
            IrError::NonFiniteAngle
        );
        assert_eq!(c.num_params(), 0);
    }

    #[test]
    fn mcp_validation() {
        let mut c = Circuit::new(3, 0);
        assert_eq!(c.mcz(&[]).unwrap_err(), IrError::EmptyQubitList);
        assert_eq!(
            c.mcz(&[0, 2, 0]).unwrap_err(),
            IrError::DuplicateQubit { qubit: 0 }
        );
        assert_eq!(
            c.cp(f64::INFINITY, 0, 1).unwrap_err(),
            IrError::NonFiniteAngle
        );
        assert!(c.mcz(&[0, 1, 2]).is_ok());
        assert_eq!(c.ops()[0].qubits(), vec![0, 1, 2]);
    }

    #[test]
    fn measure_all_needs_enough_clbits() {
        let mut c = Circuit::new(2, 1);
        assert!(c.measure_all().is_err());
    }

    #[test]
    fn params_are_counted_and_bound() {
        let mut c = Circuit::new(2, 0);
        c.rx(Angle::param(1).scaled(2.0), 0).unwrap();
        c.cp(Angle::param(0), 0, 1).unwrap();
        c.ry(0.5, 1).unwrap();
        assert_eq!(c.num_params(), 2);

        let bound = c.bind(&[0.25, 3.0]).unwrap();
        assert_eq!(bound.num_params(), 0);
        assert_eq!(
            bound.ops()[0],
            Op::Gate {
                gate: Gate::Rx(Angle::Value(6.0)),
                target: 0
            }
        );
        assert_eq!(bound.ops()[1].angle(), Some(Angle::Value(0.25)));
        assert_eq!(bound.ops()[2], c.ops()[2]);
        // The template is unchanged and can be bound again.
        assert_eq!(c.num_params(), 2);
    }

    #[test]
    fn bind_checks_value_count_and_finiteness() {
        let mut c = Circuit::new(1, 0);
        c.rz(Angle::param(0), 0).unwrap();
        assert_eq!(
            c.bind(&[]).unwrap_err(),
            IrError::ParamCountMismatch {
                expected: 1,
                got: 0
            }
        );
        assert_eq!(c.bind(&[f64::NAN]).unwrap_err(), IrError::NonFiniteAngle);
        // A numeric circuit binds with an empty slice.
        assert_eq!(Circuit::new(1, 0).bind(&[]).unwrap(), Circuit::new(1, 0));
    }

    #[test]
    fn delay_checks_its_duration() {
        let mut c = Circuit::new(2, 0);
        c.delay(100.0, TimeUnit::Ns, 1).unwrap();
        c.delay(0.0, TimeUnit::Dt, 0).unwrap();
        assert_eq!(c.ops()[0].qubits(), vec![1]);
        assert!(!c.ops()[0].is_non_unitary());
        for (value, unit) in [
            (-1.0, TimeUnit::Ns),
            (f64::NAN, TimeUnit::S),
            (f64::INFINITY, TimeUnit::Us),
            (2.5, TimeUnit::Dt),
        ] {
            assert_eq!(
                c.delay(value, unit, 0).unwrap_err(),
                IrError::InvalidDuration,
                "{value} {unit:?}"
            );
        }
        assert_eq!(
            c.delay(1.0, TimeUnit::S, 2).unwrap_err(),
            IrError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            }
        );
        assert_eq!(c.ops().len(), 2);
        // Binding leaves delays unchanged.
        assert_eq!(c.bind(&[]).unwrap(), c);
    }

    #[test]
    fn duration_converts_to_seconds() {
        assert_eq!(Duration::new(1.5, TimeUnit::Us).seconds(None), Some(1.5e-6));
        assert_eq!(Duration::new(20.0, TimeUnit::Dt).seconds(None), None);
        assert_eq!(
            Duration::new(20.0, TimeUnit::Dt).seconds(Some(0.5e-9)),
            Some(1e-8)
        );
        for unit in [
            TimeUnit::Dt,
            TimeUnit::Ns,
            TimeUnit::Us,
            TimeUnit::Ms,
            TimeUnit::S,
        ] {
            assert_eq!(TimeUnit::from_name(unit.name()), Some(unit));
        }
        assert_eq!(TimeUnit::from_name("µs"), Some(TimeUnit::Us));
        assert_eq!(TimeUnit::from_name("ps"), None);
    }

    fn x_op(target: Qubit) -> Op {
        Op::Gate {
            gate: Gate::X,
            target,
        }
    }

    #[test]
    fn conditions_compare_clbits_with_the_value_bits() {
        let reg = [true, false, true];
        assert!(holds(&Condition::bit(0, true), &reg));
        assert!(holds(&Condition::bit(1, false), &reg));
        assert!(!holds(&Condition::bit(2, false), &reg));
        // Bit i of the value is clbits[i]: c2 c0 = 1 1, c1 c2 = 0 1.
        assert!(holds(&Condition::register(vec![0, 2], 0b11), &reg));
        assert!(holds(&Condition::register(vec![1, 2], 0b10), &reg));
        assert!(!holds(&Condition::register(vec![1, 2], 0b01), &reg));
    }

    #[test]
    fn if_else_validates_its_condition_and_bodies() {
        let mut c = Circuit::new(2, 2);
        let err = |c: &mut Circuit, cond: Condition, ops: Vec<Op>| {
            c.if_else(cond, ops, Vec::new()).map(|_| ()).unwrap_err()
        };
        assert_eq!(
            err(&mut c, Condition::register(vec![], 0), vec![]),
            IrError::EmptyCondition
        );
        assert_eq!(
            err(&mut c, Condition::bit(2, true), vec![]),
            IrError::ClbitOutOfRange {
                clbit: 2,
                num_clbits: 2
            }
        );
        assert_eq!(
            err(&mut c, Condition::register(vec![1, 1], 0), vec![]),
            IrError::DuplicateClbit { clbit: 1 }
        );
        assert_eq!(
            err(&mut c, Condition::register(vec![0, 1], 4), vec![]),
            IrError::ConditionValueOutOfRange { value: 4, len: 2 }
        );
        assert_eq!(
            err(&mut c, Condition::register((0..65).collect(), 0), vec![]),
            IrError::ConditionTooWide { len: 65 }
        );
        assert_eq!(
            err(&mut c, Condition::bit(0, true), vec![x_op(2)]),
            IrError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            }
        );
        assert_eq!(
            err(
                &mut c,
                Condition::bit(0, true),
                vec![Op::Measure { qubit: 0, clbit: 5 }]
            ),
            IrError::ClbitOutOfRange {
                clbit: 5,
                num_clbits: 2
            }
        );
        assert!(c.ops().is_empty(), "a rejected block is not appended");
        // Bodies may use the same qubit in separate ops, and may be empty.
        c.if_else(
            Condition::register(vec![1, 0], 2),
            vec![x_op(1), x_op(1), Op::Measure { qubit: 1, clbit: 0 }],
            vec![x_op(0)],
        )
        .unwrap()
        .if_else(Condition::bit(1, false), vec![], vec![])
        .unwrap();
        assert_eq!(c.ops()[0].qubits(), vec![0, 1]);
        assert!(c.has_conditions() && c.has_non_unitary());
        let mut seen = 0;
        c.visit_ops(&mut |_| seen += 1);
        assert_eq!(seen, 6);
    }

    #[test]
    fn nesting_is_limited() {
        let nest = |depth: usize| {
            let mut op = x_op(0);
            for _ in 0..depth {
                op = Op::IfElse {
                    condition: Condition::bit(0, true),
                    then_ops: vec![op],
                    else_ops: Vec::new(),
                };
            }
            op
        };
        let mut c = Circuit::new(1, 1);
        assert!(c.push(nest(MAX_NESTING)).is_ok());
        assert_eq!(
            c.push(nest(MAX_NESTING + 1)).map(|_| ()),
            Err(IrError::NestingTooDeep)
        );
    }

    #[test]
    fn parameters_in_bodies_are_counted_and_bound() {
        let mut c = Circuit::new(1, 1);
        c.if_else(
            Condition::bit(0, true),
            vec![Op::Gate {
                gate: Gate::Rx(Angle::param(2)),
                target: 0,
            }],
            vec![Op::Gate {
                gate: Gate::Rz(Angle::Value(f64::NAN)),
                target: 0,
            }],
        )
        .map(|_| ())
        .unwrap_err();
        c.if_else(
            Condition::bit(0, true),
            vec![],
            vec![Op::Gate {
                gate: Gate::Rx(Angle::param(2)),
                target: 0,
            }],
        )
        .unwrap();
        assert_eq!(c.num_params(), 3);
        let bound = c.bind(&[0.0, 0.0, 0.5]).unwrap();
        let Op::IfElse { else_ops, .. } = &bound.ops()[0] else {
            panic!("an IfElse stays an IfElse")
        };
        assert_eq!(
            else_ops[0],
            Op::Gate {
                gate: Gate::Rx(Angle::Value(0.5)),
                target: 0
            }
        );
    }

    #[test]
    fn register_value_packs_clbits_little_endian() {
        let reg = [true, false, true, false];
        assert_eq!(register_value(&[], &reg), 0);
        assert_eq!(register_value(&[0], &reg), 1);
        assert_eq!(register_value(&[1], &reg), 0);
        // Bit i of the result is register[clbits[i]].
        assert_eq!(register_value(&[0, 2], &reg), 0b11);
        assert_eq!(register_value(&[1, 2], &reg), 0b10);
        assert_eq!(register_value(&[2, 1], &reg), 0b01);
        assert_eq!(register_value(&[2, 1, 0], &reg), 0b101);
    }

    #[test]
    fn loop_range_len_and_is_empty() {
        let r = LoopRange::new(0, 3);
        assert_eq!(r.len(), 3);
        assert!(!r.is_empty());

        let stepped = LoopRange {
            start: 0,
            stop: 6,
            step: 2,
        };
        assert_eq!(stepped.len(), 3);
        assert!(!stepped.is_empty());

        let empty = LoopRange {
            start: 5,
            stop: 2,
            step: 1,
        };
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        // Negative step: values 5, 3, 1.
        let neg = LoopRange {
            start: 5,
            stop: 0,
            step: -2,
        };
        assert_eq!(neg.len(), 3);
        assert!(!neg.is_empty());

        let empty_neg = LoopRange {
            start: 0,
            stop: 5,
            step: -2,
        };
        assert_eq!(empty_neg.len(), 0);
        assert!(empty_neg.is_empty());

        let zero_step = LoopRange {
            start: 0,
            stop: 5,
            step: 0,
        };
        assert_eq!(zero_step.len(), 0);
        assert!(zero_step.is_empty());

        // Extreme bounds do not overflow.
        let full_pos = LoopRange {
            start: i64::MIN,
            stop: i64::MAX,
            step: 1,
        };
        assert_eq!(full_pos.len(), u64::MAX);
        assert!(!full_pos.is_empty());

        let full_neg = LoopRange {
            start: i64::MAX,
            stop: i64::MIN,
            step: -1,
        };
        assert_eq!(full_neg.len(), u64::MAX);
        assert!(!full_neg.is_empty());
    }

    #[test]
    fn for_loop_validates_range() {
        let mut c = Circuit::new(1, 0);
        assert_eq!(
            c.for_loop(
                LoopRange {
                    start: 0,
                    stop: 3,
                    step: 0,
                },
                vec![x_op(0)],
            )
            .map(|_| ()),
            Err(IrError::ZeroStep)
        );
        assert_eq!(
            c.for_loop(
                LoopRange {
                    start: 0,
                    stop: 1 << 40,
                    step: 1,
                },
                vec![],
            )
            .map(|_| ()),
            Err(IrError::TooManyIterations { len: 1 << 40 })
        );
        assert_eq!(
            c.for_loop(LoopRange::new(0, (MAX_FOR_ITERATIONS as i64) + 1), vec![])
                .map(|_| ()),
            Err(IrError::TooManyIterations {
                len: MAX_FOR_ITERATIONS + 1,
            })
        );
        assert!(c.ops().is_empty(), "rejected for loops are not appended");
        assert!(c
            .for_loop(LoopRange::new(0, MAX_FOR_ITERATIONS as i64), vec![])
            .is_ok());
        assert!(c.for_loop(LoopRange::new(5, 2), vec![x_op(0)]).is_ok());
    }

    #[test]
    fn switch_validates_clbits_and_cases() {
        let mut c = Circuit::new(2, 2);
        assert_eq!(
            c.switch(vec![], vec![], vec![]).map(|_| ()),
            Err(IrError::EmptyCondition)
        );
        assert_eq!(
            c.switch(vec![1, 1], vec![], vec![]).map(|_| ()),
            Err(IrError::DuplicateClbit { clbit: 1 })
        );
        assert_eq!(
            c.switch(vec![2], vec![], vec![]).map(|_| ()),
            Err(IrError::ClbitOutOfRange {
                clbit: 2,
                num_clbits: 2,
            })
        );
        assert_eq!(
            c.switch(vec![0, 1], vec![Case::new(vec![4], vec![])], vec![])
                .map(|_| ()),
            Err(IrError::CaseValueOutOfRange { value: 4, len: 2 })
        );
        // Same value listed twice in one case.
        assert_eq!(
            c.switch(vec![0, 1], vec![Case::new(vec![2, 2], vec![])], vec![])
                .map(|_| ()),
            Err(IrError::DuplicateCaseValue { value: 2 })
        );
        // Same value listed in two different cases.
        assert_eq!(
            c.switch(
                vec![0, 1],
                vec![Case::new(vec![0, 1], vec![]), Case::new(vec![1, 3], vec![])],
                vec![],
            )
            .map(|_| ()),
            Err(IrError::DuplicateCaseValue { value: 1 })
        );
        assert!(c.ops().is_empty(), "rejected switches are not appended");
        assert!(c
            .switch(
                vec![0, 1],
                vec![
                    Case::new(vec![0, 3], vec![x_op(0)]),
                    Case::new(vec![2], vec![x_op(1)]),
                ],
                vec![x_op(0)],
            )
            .is_ok());
    }

    #[test]
    fn jumps_require_an_enclosing_loop() {
        let mut c = Circuit::new(1, 1);
        assert_eq!(c.push(Op::Break).map(|_| ()), Err(IrError::JumpOutsideLoop));
        assert_eq!(
            c.push(Op::Continue).map(|_| ()),
            Err(IrError::JumpOutsideLoop)
        );
        // Inside an IfElse outside any loop.
        assert_eq!(
            c.if_else(Condition::bit(0, true), vec![Op::Continue], vec![])
                .map(|_| ()),
            Err(IrError::JumpOutsideLoop)
        );
        // Inside a Switch outside any loop.
        assert_eq!(
            c.switch(vec![0], vec![Case::new(vec![0], vec![Op::Break])], vec![])
                .map(|_| ()),
            Err(IrError::JumpOutsideLoop)
        );
        // Valid inside an IfElse enclosed by a While.
        assert!(c
            .while_loop(
                Condition::bit(0, true),
                vec![Op::IfElse {
                    condition: Condition::bit(0, true),
                    then_ops: vec![Op::Break],
                    else_ops: vec![Op::Continue],
                }],
            )
            .is_ok());
        // Valid inside a Switch enclosed by a For.
        assert!(c
            .for_loop(
                LoopRange::new(0, 3),
                vec![Op::Switch {
                    value: Value::Register(vec![0]),
                    cases: vec![Case::new(vec![1], vec![Op::Break])],
                    default: vec![Op::Continue],
                }],
            )
            .is_ok());
    }

    #[test]
    fn control_flow_nesting_is_limited() {
        let wrap = |kind: usize, inner: Op| match kind {
            0 => Op::While {
                condition: Condition::bit(0, true),
                body: vec![inner],
            },
            1 => Op::For {
                range: LoopRange::new(0, 2),
                body: vec![inner],
            },
            _ => Op::Switch {
                value: Value::Register(vec![0]),
                cases: vec![Case::new(vec![0], vec![inner])],
                default: Vec::new(),
            },
        };
        let nest = |depth: usize, kind_at: &dyn Fn(usize) -> usize| {
            let mut op = x_op(0);
            for level in 0..depth {
                op = wrap(kind_at(level), op);
            }
            op
        };

        let mut c = Circuit::new(1, 1);
        for kind in 0..3 {
            assert!(c.push(nest(MAX_NESTING, &|_| kind)).is_ok());
            assert_eq!(
                c.push(nest(MAX_NESTING + 1, &|_| kind)).map(|_| ()),
                Err(IrError::NestingTooDeep)
            );
        }
        // Mixed While / For / Switch nesting shares the same depth limit.
        assert!(c.push(nest(MAX_NESTING, &|level| level % 3)).is_ok());
        assert_eq!(
            c.push(nest(MAX_NESTING + 1, &|level| level % 3))
                .map(|_| ()),
            Err(IrError::NestingTooDeep)
        );
    }

    #[test]
    fn control_flow_op_metadata_and_circuit_queries() {
        let if_else = Op::IfElse {
            condition: Condition::bit(0, true),
            then_ops: vec![x_op(2)],
            else_ops: vec![x_op(0)],
        };
        let while_op = Op::While {
            condition: Condition::bit(0, true),
            body: vec![x_op(2), x_op(0)],
        };
        let for_op = Op::For {
            range: LoopRange::new(0, 2),
            body: vec![x_op(1), Op::Break],
        };
        let switch_op = Op::Switch {
            value: Value::Register(vec![0, 1]),
            cases: vec![
                Case::new(vec![0], vec![x_op(2)]),
                Case::new(vec![1], vec![x_op(0), x_op(2)]),
            ],
            default: vec![x_op(1)],
        };

        // Op::bodies order: then then else; cases in order then default.
        assert_eq!(if_else.bodies(), vec![&[x_op(2)][..], &[x_op(0)][..]]);
        assert_eq!(while_op.bodies(), vec![&[x_op(2), x_op(0)][..]]);
        assert_eq!(for_op.bodies(), vec![&[x_op(1), Op::Break][..]]);
        assert_eq!(
            switch_op.bodies(),
            vec![&[x_op(2)][..], &[x_op(0), x_op(2)][..], &[x_op(1)][..]]
        );
        assert!(Op::Break.bodies().is_empty());
        assert!(Op::Continue.bodies().is_empty());

        // Op::qubits is the sorted union of body qubits, and empty for jumps.
        assert_eq!(while_op.qubits(), vec![0, 2]);
        assert_eq!(for_op.qubits(), vec![1]);
        assert_eq!(switch_op.qubits(), vec![0, 1, 2]);
        assert!(Op::Break.qubits().is_empty());
        assert!(Op::Continue.qubits().is_empty());

        // is_block and is_non_unitary for each control-flow op.
        for block in [&if_else, &while_op, &for_op, &switch_op] {
            assert!(block.is_block());
            assert!(block.is_non_unitary());
        }
        for jump in [Op::Break, Op::Continue] {
            assert!(!jump.is_block());
            assert!(jump.is_non_unitary());
        }

        // Circuit::has_conditions and Circuit::has_loops.
        let mut plain = Circuit::new(3, 2);
        plain.x(0).unwrap();
        assert!(!plain.has_conditions());
        assert!(!plain.has_loops());

        let mut with_for = Circuit::new(3, 2);
        with_for.push(for_op).unwrap();
        assert!(with_for.has_conditions());
        assert!(with_for.has_loops());

        let mut with_switch = Circuit::new(3, 2);
        with_switch.push(switch_op).unwrap();
        assert!(with_switch.has_conditions());
        assert!(!with_switch.has_loops());

        let mut nested_while = Circuit::new(3, 2);
        nested_while
            .if_else(Condition::bit(0, true), vec![while_op], vec![])
            .unwrap();
        assert!(nested_while.has_conditions());
        assert!(nested_while.has_loops());
    }

    #[test]
    fn parameters_in_loops_and_switch_are_counted_and_bound() {
        let mut c = Circuit::new(1, 2);
        c.while_loop(
            Condition::bit(0, true),
            vec![Op::Gate {
                gate: Gate::Rx(Angle::param(0)),
                target: 0,
            }],
        )
        .unwrap();
        c.for_loop(
            LoopRange::new(0, 2),
            vec![Op::Gate {
                gate: Gate::Ry(Angle::param(1).scaled(2.0)),
                target: 0,
            }],
        )
        .unwrap();
        c.switch(
            vec![0, 1],
            vec![Case::new(
                vec![1],
                vec![Op::Gate {
                    gate: Gate::Rz(Angle::param(2)),
                    target: 0,
                }],
            )],
            vec![Op::Gate {
                gate: Gate::Phase(Angle::param(3)),
                target: 0,
            }],
        )
        .unwrap();
        assert_eq!(c.num_params(), 4);

        let bound = c.bind(&[0.5, 1.0, 1.5, 2.0]).unwrap();
        assert_eq!(bound.num_params(), 0);
        let mut values = Vec::new();
        bound.visit_ops(&mut |op| {
            if let Some(angle) = op.angle() {
                assert!(
                    matches!(angle, Angle::Value(_)),
                    "bound circuit must not contain Param: {angle:?}"
                );
                values.push(angle.value().unwrap());
            }
        });
        assert_eq!(values, vec![0.5, 2.0, 1.5, 2.0]);
    }
}
