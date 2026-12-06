//! Circuit IR: the instruction-set contract every Q-Core frontend compiles to.
//!
//! Qubit `q` is bit `q` of a basis-state index (little-endian, Qiskit ordering).

mod pauli;

pub use pauli::{sparse_label, Observable, PauliString};

use std::fmt;

/// Index of a qubit inside a circuit.
pub type Qubit = usize;
/// Index of a classical bit inside a circuit.
pub type Clbit = usize;

/// A rotation angle in radians: a fixed value, or `coeff × params[index]` bound later.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Angle {
    Value(f64),
    Param { index: usize, coeff: f64 },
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
        }
    }

    /// The numeric value, or `None` while the angle still depends on a parameter.
    pub fn value(self) -> Option<f64> {
        match self {
            Angle::Value(v) => Some(v),
            Angle::Param { .. } => None,
        }
    }

    fn is_finite(self) -> bool {
        match self {
            Angle::Value(v) => v.is_finite(),
            Angle::Param { coeff, .. } => coeff.is_finite(),
        }
    }

    fn param_index(self) -> Option<usize> {
        match self {
            Angle::Value(_) => None,
            Angle::Param { index, .. } => Some(index),
        }
    }

    /// Substitutes `params`; the caller has checked the length.
    fn bind(self, params: &[f64]) -> Angle {
        match self {
            Angle::Value(v) => Angle::Value(v),
            Angle::Param { index, coeff } => Angle::Value(coeff * params[index]),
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

/// A classical condition: true when `clbits[i]` equals bit `i` of `value` for every
/// `i` (little-endian, as Qiskit compares a register with an integer). A single clbit
/// is a register of length one. [`Circuit::push`] checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Condition {
    pub clbits: Vec<Clbit>,
    pub value: u64,
}

impl Condition {
    /// True when `clbit` holds `value`.
    pub fn bit(clbit: Clbit, value: bool) -> Self {
        Self {
            clbits: vec![clbit],
            value: u64::from(value),
        }
    }

    /// True when the register `clbits` (bit `i` of `value` is `clbits[i]`) equals `value`.
    pub fn register(clbits: Vec<Clbit>, value: u64) -> Self {
        Self { clbits, value }
    }

    /// Evaluates the condition on `register` (every clbit in range, as `push` checked).
    pub fn holds(&self, register: &[bool]) -> bool {
        self.clbits
            .iter()
            .enumerate()
            .all(|(i, &c)| register[c] == (self.value >> i & 1 == 1))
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
}

impl Op {
    /// Qubits this operation acts on.
    /// For an [`Op::IfElse`], the sorted union of both bodies' qubits.
    pub fn qubits(&self) -> Vec<Qubit> {
        match *self {
            Op::IfElse {
                ref then_ops,
                ref else_ops,
                ..
            } => {
                let mut qubits: Vec<Qubit> = then_ops
                    .iter()
                    .chain(else_ops)
                    .flat_map(Op::qubits)
                    .collect();
                qubits.sort_unstable();
                qubits.dedup();
                qubits
            }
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

    /// True for operations that are not unitary (measure, reset) and for conditional
    /// blocks, which read the classical register.
    pub fn is_non_unitary(&self) -> bool {
        matches!(
            self,
            Op::Measure { .. } | Op::Reset { .. } | Op::IfElse { .. }
        )
    }

    /// Calls `f` on this op and, for an [`Op::IfElse`], on every op of its bodies
    /// (then before else), depth first.
    pub fn visit(&self, f: &mut dyn FnMut(&Op)) {
        f(self);
        if let Op::IfElse {
            then_ops, else_ops, ..
        } = self
        {
            for op in then_ops.iter().chain(else_ops) {
                op.visit(f);
            }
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
    /// Conditional blocks nest deeper than [`MAX_NESTING`].
    NestingTooDeep,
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
            IrError::NestingTooDeep => write!(
                f,
                "conditional blocks nest deeper than {MAX_NESTING} levels"
            ),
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
}

impl Circuit {
    pub fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            num_qubits,
            num_clbits,
            num_params: 0,
            ops: Vec::new(),
        }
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

    /// True when the circuit contains a measurement, reset or conditional block.
    pub fn has_non_unitary(&self) -> bool {
        self.ops.iter().any(Op::is_non_unitary)
    }

    /// True when the circuit contains an [`Op::IfElse`].
    pub fn has_conditions(&self) -> bool {
        self.ops.iter().any(|op| matches!(op, Op::IfElse { .. }))
    }

    /// Calls `f` on every op, the ops inside conditional blocks included (see [`Op::visit`]).
    pub fn visit_ops(&self, f: &mut dyn FnMut(&Op)) {
        for op in &self.ops {
            op.visit(f);
        }
    }

    /// Validates `op` against this circuit's sizes, then appends it. The ops of an
    /// [`Op::IfElse`] are validated by the same rules, recursively.
    pub fn push(&mut self, op: Op) -> Result<&mut Self, IrError> {
        let num_params = self.check(&op, 0)?;
        self.num_params = self.num_params.max(num_params);
        self.ops.push(op);
        Ok(self)
    }

    /// Checks `op` at nesting `depth`; returns the number of parameters it needs.
    fn check(&self, op: &Op, depth: usize) -> Result<usize, IrError> {
        if let Op::IfElse {
            condition,
            then_ops,
            else_ops,
        } = op
        {
            if depth >= MAX_NESTING {
                return Err(IrError::NestingTooDeep);
            }
            self.check_condition(condition)?;
            let mut num_params = 0;
            for body_op in then_ops.iter().chain(else_ops) {
                num_params = num_params.max(self.check(body_op, depth + 1)?);
            }
            return Ok(num_params);
        }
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
            if let Some(index) = angle.param_index() {
                num_params = index + 1;
            }
        }
        Ok(num_params)
    }

    fn check_condition(&self, condition: &Condition) -> Result<(), IrError> {
        let len = condition.clbits.len();
        if len == 0 {
            return Err(IrError::EmptyCondition);
        }
        if len > 64 {
            return Err(IrError::ConditionTooWide { len });
        }
        for (i, &clbit) in condition.clbits.iter().enumerate() {
            if clbit >= self.num_clbits {
                return Err(IrError::ClbitOutOfRange {
                    clbit,
                    num_clbits: self.num_clbits,
                });
            }
            if condition.clbits[..i].contains(&clbit) {
                return Err(IrError::DuplicateClbit { clbit });
            }
        }
        if len < 64 && condition.value >> len != 0 {
            return Err(IrError::ConditionValueOutOfRange {
                value: condition.value,
                len,
            });
        }
        Ok(())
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

    /// Measures qubit `i` into clbit `i` for every qubit.
    pub fn measure_all(&mut self) -> Result<&mut Self, IrError> {
        for q in 0..self.num_qubits {
            self.measure(q, q)?;
        }
        Ok(self)
    }
}

/// `op` with every parameter replaced by `values[index]` (inside conditional blocks too).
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
            then_ops: then_ops.iter().map(|op| bind_op(op, values)).collect(),
            else_ops: else_ops.iter().map(|op| bind_op(op, values)).collect(),
        },
        ref other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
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
        assert!(Condition::bit(0, true).holds(&reg));
        assert!(Condition::bit(1, false).holds(&reg));
        assert!(!Condition::bit(2, false).holds(&reg));
        // Bit i of the value is clbits[i]: c2 c0 = 1 1, c1 c2 = 0 1.
        assert!(Condition::register(vec![0, 2], 0b11).holds(&reg));
        assert!(Condition::register(vec![1, 2], 0b10).holds(&reg));
        assert!(!Condition::register(vec![1, 2], 0b01).holds(&reg));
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
}
