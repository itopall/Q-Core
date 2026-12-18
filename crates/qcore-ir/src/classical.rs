//! Classical variables and expressions (M15, `docs/classical-variables.md`).
//!
//! Types, variables, the [`Expr`] tree with its typing rules (which follow Qiskit's
//! `qiskit.circuit.classical.expr`), and one evaluator with the value rules of the
//! design record (D2): `Uint` arithmetic wraps, shifts are logical, `Div` rounds toward
//! zero and a zero divisor is an error.

use crate::{Clbit, IrError};
use std::fmt;

/// The type of a classical value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassicalType {
    Bool,
    /// An unsigned integer of 1 to 64 bits.
    Uint(u8),
    /// An IEEE-754 binary64 number (OpenQASM `float[64]`). Its values travel as their
    /// `f64::to_bits` pattern in the same `u64` slots as the other types
    /// (`docs/classical-extensions.md`, D1).
    Float,
}

impl ClassicalType {
    /// The number of bits: 1 for `Bool`, 64 for `Float` (its bit pattern).
    pub fn width(self) -> u8 {
        match self {
            ClassicalType::Bool => 1,
            ClassicalType::Uint(n) => n,
            ClassicalType::Float => 64,
        }
    }

    /// True for `Bool`, `Float` and a `Uint` of 1 to 64 bits.
    pub fn is_valid(self) -> bool {
        matches!(self, ClassicalType::Bool | ClassicalType::Float)
            || (1..=64).contains(&self.width())
    }

    /// True when `value` is a value of this type (`Bool` holds 0 and 1; every bit pattern
    /// is a `Float`, NaN and the infinities included).
    pub fn fits(self, value: u64) -> bool {
        value & !self.mask() == 0
    }

    /// The value bits of this type: `2^width - 1`.
    pub fn mask(self) -> u64 {
        mask(self.width())
    }
}

impl fmt::Display for ClassicalType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClassicalType::Bool => write!(f, "bool"),
            ClassicalType::Uint(n) => write!(f, "uint[{n}]"),
            ClassicalType::Float => write!(f, "float[64]"),
        }
    }
}

fn mask(width: u8) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// A variable of a circuit: an index into [`Circuit::vars`](crate::Circuit::vars).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Var(pub u32);

/// A declared variable: its name, type and the value it holds when a run starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VarDecl {
    pub name: String,
    pub ty: ClassicalType,
    pub init: u64,
}

/// A unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Flips the bits of a `Bool` or a `Uint` (the result keeps the operand's type).
    BitNot,
    /// True when the operand is zero (`Bool` result; a `Uint` counts as non-zero).
    LogicNot,
    /// The negation of a `Float` (flips its sign bit); refused on every other type, as
    /// Qiskit refuses `NEGATE` on `Uint`.
    Negate,
}

/// A binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    BitAnd,
    BitOr,
    BitXor,
    LogicAnd,
    LogicOr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    Add,
    Sub,
    Mul,
    Div,
}

impl BinaryOp {
    fn name(self) -> &'static str {
        match self {
            BinaryOp::BitAnd => "bit_and",
            BinaryOp::BitOr => "bit_or",
            BinaryOp::BitXor => "bit_xor",
            BinaryOp::LogicAnd => "logic_and",
            BinaryOp::LogicOr => "logic_or",
            BinaryOp::Eq => "equal",
            BinaryOp::Ne => "not_equal",
            BinaryOp::Lt => "less",
            BinaryOp::Le => "less_equal",
            BinaryOp::Gt => "greater",
            BinaryOp::Ge => "greater_equal",
            BinaryOp::Shl => "shift_left",
            BinaryOp::Shr => "shift_right",
            BinaryOp::Add => "add",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul => "mul",
            BinaryOp::Div => "div",
        }
    }
}

/// An expression over clbits, registers, variables and literals.
///
/// [`Circuit::push`](crate::Circuit::push) types every expression it meets; the typing
/// rules are Qiskit's (`docs/classical-variables.md`, "Observed behaviour"):
///
/// - `BitAnd`, `BitOr`, `BitXor` take two `Bool`s or two `Uint`s, never one of each;
///   `Eq` and `Ne` take two of a kind and give `Bool`; `Lt`, `Le`, `Gt`, `Ge` take two
///   `Uint`s and give `Bool`; `Add`, `Sub`, `Mul`, `Div` take two `Uint`s.
/// - A binary operator on `Uint(m)` and `Uint(n)` has type `Uint(max(m, n))`, except a
///   shift, which keeps the left operand's type whatever the amount's type is.
/// - `LogicAnd` and `LogicOr` take any two operands (a `Uint` counts as non-zero) and
///   give `Bool`; `LogicNot` too; `BitNot` keeps its operand's type.
/// - A [`Expr::Literal`] operand wider than the other (non-literal) operand is refused.
/// - A cast changes between `Bool` and `Uint(n)`, between `Uint` widths, and between
///   `Float` and the others.
/// - `Float` (M21, `docs/classical-extensions.md`): `Add`, `Sub`, `Mul`, `Div` and the
///   comparisons on two `Float`s, `Negate` on a `Float` only; no bit, shift or logical
///   operator, and no mixing with `Uint` or `Bool` without a cast.
/// - `Index` takes a `Uint` and a `Uint` index and gives a `Bool`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// A constant: `value` must fit `ty`.
    Literal {
        ty: ClassicalType,
        value: u64,
    },
    /// One classical bit, a `Bool`.
    Clbit(Clbit),
    /// A register of clbits: a `Uint` of its length, bit `i` being `clbits[i]`.
    Register(Vec<Clbit>),
    Var(Var),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Cast(ClassicalType, Box<Expr>),
    /// Bit `index` of a `Uint` value (bit 0 the least significant), a `Bool`; `index` is a
    /// `Uint` expression. Past the width it fails the run ([`EvalError::IndexOutOfRange`]);
    /// a literal index past it is refused by `push`.
    Index(Box<Expr>, Box<Expr>),
}

impl Expr {
    /// A `Bool` constant.
    pub fn bool(value: bool) -> Self {
        Expr::Literal {
            ty: ClassicalType::Bool,
            value: u64::from(value),
        }
    }

    /// An integer constant of the narrowest `Uint` that holds it (0 is `uint[1]`), as
    /// Qiskit lifts a Python integer.
    pub fn uint(value: u64) -> Self {
        let width = (64 - value.leading_zeros()).max(1) as u8;
        Expr::Literal {
            ty: ClassicalType::Uint(width),
            value,
        }
    }

    /// A `Float` constant (`push` refuses a NaN, which has no OpenQASM literal; an
    /// infinity is written `inf`, as Qiskit writes it).
    pub fn float(value: f64) -> Self {
        Expr::Literal {
            ty: ClassicalType::Float,
            value: value.to_bits(),
        }
    }

    /// Bit `index` of the `Uint` value `target`.
    pub fn index(target: Expr, index: Expr) -> Self {
        Expr::Index(Box::new(target), Box::new(index))
    }

    /// An integer constant of the given `Uint` width (checked by `push`).
    pub fn uint_of(width: u8, value: u64) -> Self {
        Expr::Literal {
            ty: ClassicalType::Uint(width),
            value,
        }
    }

    /// The `Bool` read of one clbit.
    pub fn clbit(clbit: Clbit) -> Self {
        Expr::Clbit(clbit)
    }

    /// The `Uint` read of a register of clbits.
    pub fn register(clbits: Vec<Clbit>) -> Self {
        Expr::Register(clbits)
    }

    pub fn var(var: Var) -> Self {
        Expr::Var(var)
    }

    pub fn unary(op: UnaryOp, operand: Expr) -> Self {
        Expr::Unary(op, Box::new(operand))
    }

    pub fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Self {
        Expr::Binary(op, Box::new(lhs), Box::new(rhs))
    }

    pub fn cast(ty: ClassicalType, operand: Expr) -> Self {
        Expr::Cast(ty, Box::new(operand))
    }

    /// The type of the expression in a circuit of `num_clbits` clbits that declares
    /// `vars`, or the reason it is refused.
    pub fn ty(&self, num_clbits: usize, vars: &[VarDecl]) -> Result<ClassicalType, IrError> {
        match self {
            Expr::Literal { ty, value } => {
                check_type(*ty)?;
                if !ty.fits(*value) {
                    return Err(type_error(format!("literal {value} does not fit {ty}")));
                }
                // ±∞ is a literal (Qiskit writes `inf`); NaN has none.
                if *ty == ClassicalType::Float && f64::from_bits(*value).is_nan() {
                    return Err(type_error(format!(
                        "a float literal must not be NaN, got {}",
                        f64::from_bits(*value)
                    )));
                }
                Ok(*ty)
            }
            Expr::Clbit(c) => {
                check_clbits(std::slice::from_ref(c), num_clbits)?;
                Ok(ClassicalType::Bool)
            }
            Expr::Register(clbits) => {
                check_clbits(clbits, num_clbits)?;
                Ok(ClassicalType::Uint(clbits.len() as u8))
            }
            Expr::Var(v) => vars
                .get(v.0 as usize)
                .map(|d| d.ty)
                .ok_or(IrError::UnknownVar { var: v.0 }),
            Expr::Unary(op, operand) => {
                let ty = operand.ty(num_clbits, vars)?;
                match (op, ty) {
                    (UnaryOp::Negate, ClassicalType::Float) => Ok(ty),
                    (UnaryOp::Negate, _) => Err(type_error(format!(
                        "negate({ty}): only a float can be negated"
                    ))),
                    (UnaryOp::BitNot | UnaryOp::LogicNot, ClassicalType::Float) => Err(type_error(
                        format!("{op:?}({ty}): a float takes no bit or logical operator"),
                    )),
                    (UnaryOp::BitNot, _) => Ok(ty),
                    (UnaryOp::LogicNot, _) => Ok(ClassicalType::Bool),
                }
            }
            Expr::Binary(op, lhs, rhs) => {
                let a = lhs.ty(num_clbits, vars)?;
                let b = rhs.ty(num_clbits, vars)?;
                binary_type(*op, (a, is_literal(lhs)), (b, is_literal(rhs)))
            }
            Expr::Cast(ty, operand) => {
                check_type(*ty)?;
                operand.ty(num_clbits, vars)?;
                Ok(*ty)
            }
            Expr::Index(target, index) => {
                let width = match target.ty(num_clbits, vars)? {
                    ClassicalType::Uint(n) => n,
                    ty => {
                        return Err(type_error(format!(
                            "index({ty}, …): only a uint is indexed"
                        )))
                    }
                };
                match index.ty(num_clbits, vars)? {
                    ClassicalType::Uint(_) => {}
                    ty => return Err(type_error(format!("index(…, {ty}): an index is a uint"))),
                }
                if let Expr::Literal { value, .. } = **index {
                    if value >= u64::from(width) {
                        return Err(IrError::IndexOutOfRange {
                            index: value,
                            width,
                        });
                    }
                }
                Ok(ClassicalType::Bool)
            }
        }
    }

    /// Evaluates the expression (already accepted by `push`) on `env`.
    pub fn eval(&self, env: &Env<'_>) -> Result<u64, EvalError> {
        self.eval_typed(env).map(|(_, value)| value)
    }

    fn eval_typed(&self, env: &Env<'_>) -> Result<(ClassicalType, u64), EvalError> {
        Ok(match self {
            Expr::Literal { ty, value } => (*ty, *value),
            Expr::Clbit(c) => (ClassicalType::Bool, u64::from(env.register[*c])),
            Expr::Register(clbits) => (
                ClassicalType::Uint(clbits.len() as u8),
                clbits
                    .iter()
                    .enumerate()
                    .fold(0, |v, (i, &c)| v | (u64::from(env.register[c]) << i)),
            ),
            Expr::Var(v) => (env.decls[v.0 as usize].ty, env.values[v.0 as usize]),
            Expr::Unary(op, operand) => {
                let (ty, v) = operand.eval_typed(env)?;
                match op {
                    UnaryOp::BitNot => (ty, !v & ty.mask()),
                    UnaryOp::LogicNot => (ClassicalType::Bool, u64::from(v == 0)),
                    UnaryOp::Negate => (ty, (-f64::from_bits(v)).to_bits()),
                }
            }
            Expr::Binary(op, lhs, rhs) => eval_binary(*op, lhs, rhs, env)?,
            Expr::Cast(ty, operand) => {
                let (from, v) = operand.eval_typed(env)?;
                (*ty, cast(*ty, from, v)?)
            }
            Expr::Index(target, index) => {
                let (ty, t) = target.eval_typed(env)?;
                let (_, k) = index.eval_typed(env)?;
                if k >= u64::from(ty.width()) {
                    return Err(EvalError::IndexOutOfRange {
                        index: k,
                        width: ty.width(),
                    });
                }
                (ClassicalType::Bool, t >> k & 1)
            }
        })
    }
}

/// The value `v` of type `from` cast to `to` (`docs/classical-extensions.md` D2 for the
/// `Float` cases): `Uint`/`Bool` → `Float` rounds to nearest, `Float` → `Bool` is
/// `x != 0.0` (NaN is true), `Float` → `Uint(n)` truncates toward zero and fails for NaN
/// or a result outside `0 ..= 2^n − 1`.
fn cast(to: ClassicalType, from: ClassicalType, v: u64) -> Result<u64, EvalError> {
    use ClassicalType::{Bool, Float, Uint};
    Ok(match (to, from) {
        (Float, Float) => v,
        (Float, _) => (v as f64).to_bits(),
        (Bool, Float) => u64::from(f64::from_bits(v) != 0.0),
        (Uint(n), Float) => {
            let x = f64::from_bits(v).trunc();
            // 2^n is exact in binary64 for n ≤ 64.
            let limit = (1u128 << n) as f64;
            if x.is_nan() || x < 0.0 || x >= limit {
                return Err(EvalError::CastOutOfRange { bits: v, to });
            }
            x as u64
        }
        (Bool, _) => u64::from(v != 0),
        (Uint(_), _) => v & to.mask(),
    })
}

fn is_literal(e: &Expr) -> bool {
    matches!(e, Expr::Literal { .. })
}

fn type_error(message: String) -> IrError {
    IrError::ExprType(message)
}

fn check_type(ty: ClassicalType) -> Result<(), IrError> {
    if ty.is_valid() {
        Ok(())
    } else {
        Err(type_error(format!(
            "{ty} is not a valid type (1 to 64 bits)"
        )))
    }
}

/// A register's clbits obey the rules of a condition: 1 to 64 of them, in range, distinct.
pub(crate) fn check_clbits(clbits: &[Clbit], num_clbits: usize) -> Result<(), IrError> {
    let len = clbits.len();
    if len == 0 {
        return Err(IrError::EmptyCondition);
    }
    if len > 64 {
        return Err(IrError::ConditionTooWide { len });
    }
    for (i, &clbit) in clbits.iter().enumerate() {
        if clbit >= num_clbits {
            return Err(IrError::ClbitOutOfRange { clbit, num_clbits });
        }
        if clbits[..i].contains(&clbit) {
            return Err(IrError::DuplicateClbit { clbit });
        }
    }
    Ok(())
}

fn binary_type(
    op: BinaryOp,
    (a, a_literal): (ClassicalType, bool),
    (b, b_literal): (ClassicalType, bool),
) -> Result<ClassicalType, IrError> {
    use BinaryOp::*;
    use ClassicalType::{Bool, Uint};
    let refuse = |why: &str| {
        Err(type_error(format!(
            "{}({a}, {b}): {why}",
            op.name(),
            a = a,
            b = b
        )))
    };
    // `Float` takes `Float` only: arithmetic gives a `Float`, comparisons a `Bool`, and
    // bit, shift and logical operators refuse it (docs/classical-extensions.md).
    if a == ClassicalType::Float || b == ClassicalType::Float {
        return match (op, a == b) {
            (Add | Sub | Mul | Div, true) => Ok(ClassicalType::Float),
            (Eq | Ne | Lt | Le | Gt | Ge, true) => Ok(Bool),
            (Add | Sub | Mul | Div | Eq | Ne | Lt | Le | Gt | Ge, false) => {
                refuse("a float takes a float operand (cast the other)")
            }
            _ => refuse("a float takes no bit, shift or logical operator"),
        };
    }
    match op {
        LogicAnd | LogicOr => return Ok(Bool),
        Shl | Shr => {
            return match (a, b) {
                (Uint(_), Uint(_)) => Ok(a),
                _ => refuse("a shift takes two uint operands"),
            }
        }
        _ => {}
    }
    // A literal wider than the other operand is refused (Qiskit does not narrow it).
    if (a_literal && !b_literal && a.width() > b.width())
        || (b_literal && !a_literal && b.width() > a.width())
    {
        return refuse("the literal is wider than the other operand");
    }
    match (op, a, b) {
        (BitAnd | BitOr | BitXor | Eq | Ne, Bool, Bool) => Ok(Bool),
        (BitAnd | BitOr | BitXor, Uint(m), Uint(n)) => Ok(Uint(m.max(n))),
        (Eq | Ne | Lt | Le | Gt | Ge, Uint(_), Uint(_)) => Ok(Bool),
        (Add | Sub | Mul | Div, Uint(m), Uint(n)) => Ok(Uint(m.max(n))),
        (BitAnd | BitOr | BitXor | Eq | Ne, _, _) => refuse("the operands are not of one kind"),
        (Lt | Le | Gt | Ge, _, _) => refuse("an ordering takes two uint operands"),
        _ => refuse("an arithmetic operator takes two uint operands"),
    }
}

/// The classical state an expression reads: the clbit register and the variables.
#[derive(Clone, Copy, Debug)]
pub struct Env<'a> {
    pub register: &'a [bool],
    pub decls: &'a [VarDecl],
    /// One value per declared variable (masked to its type).
    pub values: &'a [u64],
}

impl<'a> Env<'a> {
    /// An environment with no variables.
    pub fn register_only(register: &'a [bool]) -> Self {
        Env {
            register,
            decls: &[],
            values: &[],
        }
    }
}

/// A failure while evaluating an expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalError {
    /// A `Uint` `Div` met a zero divisor (a `Float` one gives ±inf or NaN).
    DivisionByZero,
    /// A `Float` cast to a `Uint` was NaN or did not fit once truncated; `bits` is the
    /// float's bit pattern (`f64::from_bits` reads it).
    CastOutOfRange { bits: u64, to: ClassicalType },
    /// An `Index` read or wrote a bit at or past the value's width.
    IndexOutOfRange { index: u64, width: u8 },
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::DivisionByZero => write!(f, "division by zero"),
            EvalError::CastOutOfRange { bits, to } => {
                write!(f, "{} does not fit {to}", f64::from_bits(*bits))
            }
            EvalError::IndexOutOfRange { index, width } => {
                write!(f, "index {index} out of range for {width} bits")
            }
        }
    }
}

impl std::error::Error for EvalError {}

fn eval_binary(
    op: BinaryOp,
    lhs: &Expr,
    rhs: &Expr,
    env: &Env<'_>,
) -> Result<(ClassicalType, u64), EvalError> {
    use BinaryOp::*;
    use ClassicalType::{Bool, Uint};
    let (ta, a) = lhs.eval_typed(env)?;
    // The logical operators stop at the left operand when it decides the result, so a
    // guard such as `d != 0 && n / d > 1` does not divide by zero.
    match op {
        LogicAnd if a == 0 => return Ok((Bool, 0)),
        LogicOr if a != 0 => return Ok((Bool, 1)),
        _ => {}
    }
    let (tb, b) = rhs.eval_typed(env)?;
    if ta == ClassicalType::Float {
        return Ok(eval_float(op, f64::from_bits(a), f64::from_bits(b)));
    }
    let wide = Uint(ta.width().max(tb.width()));
    let m = wide.mask();
    Ok(match op {
        BitAnd => (if ta == Bool { Bool } else { wide }, a & b),
        BitOr => (if ta == Bool { Bool } else { wide }, a | b),
        BitXor => (if ta == Bool { Bool } else { wide }, a ^ b),
        LogicAnd | LogicOr => (Bool, u64::from(b != 0)),
        Eq => (Bool, u64::from(a == b)),
        Ne => (Bool, u64::from(a != b)),
        Lt => (Bool, u64::from(a < b)),
        Le => (Bool, u64::from(a <= b)),
        Gt => (Bool, u64::from(a > b)),
        Ge => (Bool, u64::from(a >= b)),
        Shl => (
            ta,
            if b >= u64::from(ta.width()) {
                0
            } else {
                a << b & ta.mask()
            },
        ),
        Shr => (
            ta,
            if b >= u64::from(ta.width()) {
                0
            } else {
                a >> b
            },
        ),
        Add => (wide, a.wrapping_add(b) & m),
        Sub => (wide, a.wrapping_sub(b) & m),
        Mul => (wide, a.wrapping_mul(b) & m),
        Div => {
            if b == 0 {
                return Err(EvalError::DivisionByZero);
            }
            (wide, a / b)
        }
    })
}

/// A binary operator on two `Float`s, one IEEE-754 rounding each (no fused operations,
/// so the result does not depend on the CPU); a division by zero gives ±inf or NaN.
fn eval_float(op: BinaryOp, a: f64, b: f64) -> (ClassicalType, u64) {
    use BinaryOp::*;
    let float = |x: f64| (ClassicalType::Float, x.to_bits());
    let bool = |x: bool| (ClassicalType::Bool, u64::from(x));
    match op {
        Add => float(a + b),
        Sub => float(a - b),
        Mul => float(a * b),
        Div => float(a / b),
        Eq => bool(a == b),
        Ne => bool(a != b),
        Lt => bool(a < b),
        Le => bool(a <= b),
        Gt => bool(a > b),
        Ge => bool(a >= b),
        // `push` refuses every other operator on a `Float`.
        BitAnd | BitOr | BitXor | LogicAnd | LogicOr | Shl | Shr => {
            unreachable!("typing refuses {op:?} on a float")
        }
    }
}

/// What a [`Op::Store`](crate::Op::Store) writes to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Var(Var),
    /// One clbit, a `Bool`; a classical write, no readout error applies to it.
    Clbit(Clbit),
    /// A register of clbits, a `Uint` of its length: the value's low bits, bit `i` into
    /// `clbits[i]`.
    Register(Vec<Clbit>),
    /// Bit `index` of a `Uint` variable, a `Bool`; the other bits keep their value. A
    /// literal index past the width is refused by `push`, a computed one fails the run.
    Index(Var, Expr),
}

impl Target {
    /// The target's type, or the reason it is refused.
    pub fn ty(&self, num_clbits: usize, vars: &[VarDecl]) -> Result<ClassicalType, IrError> {
        match self {
            Target::Var(v) => vars
                .get(v.0 as usize)
                .map(|d| d.ty)
                .ok_or(IrError::UnknownVar { var: v.0 }),
            Target::Clbit(c) => {
                check_clbits(std::slice::from_ref(c), num_clbits)?;
                Ok(ClassicalType::Bool)
            }
            Target::Register(clbits) => {
                check_clbits(clbits, num_clbits)?;
                Ok(ClassicalType::Uint(clbits.len() as u8))
            }
            Target::Index(var, index) => {
                Expr::index(Expr::Var(*var), index.clone()).ty(num_clbits, vars)
            }
        }
    }

    /// Writes `value` (already evaluated) into the target: a variable takes it, a clbit
    /// its truth, a register its low bits, an `Index` one bit of its variable (the index
    /// evaluated on the state before the write).
    pub fn write(
        &self,
        value: u64,
        register: &mut [bool],
        decls: &[VarDecl],
        values: &mut [u64],
    ) -> Result<(), EvalError> {
        match self {
            Target::Var(var) => values[var.0 as usize] = value,
            Target::Clbit(c) => register[*c] = value != 0,
            Target::Register(clbits) => {
                for (i, &c) in clbits.iter().enumerate() {
                    register[c] = value >> i & 1 == 1;
                }
            }
            Target::Index(var, index) => {
                let env = Env {
                    register,
                    decls,
                    values,
                };
                let k = index.eval(&env)?;
                let width = decls[var.0 as usize].ty.width();
                if k >= u64::from(width) {
                    return Err(EvalError::IndexOutOfRange { index: k, width });
                }
                let slot = &mut values[var.0 as usize];
                *slot = *slot & !(1 << k) | u64::from(value != 0) << k;
            }
        }
        Ok(())
    }
}

/// True when a value of type `value` can be stored into `target` with no cast: `Bool`
/// into `Bool`, `Uint(m)` into `Uint(n)` with `m <= n`.
pub(crate) fn store_accepts(target: ClassicalType, value: ClassicalType) -> bool {
    match (target, value) {
        (ClassicalType::Bool, ClassicalType::Bool) => true,
        (ClassicalType::Uint(n), ClassicalType::Uint(m)) => m <= n,
        (ClassicalType::Float, ClassicalType::Float) => true,
        _ => false,
    }
}

/// What an [`Op::Switch`](crate::Op::Switch) reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    /// The register `clbits`, bit `i` of the value being `clbits[i]` (M12).
    Register(Vec<Clbit>),
    /// An expression of type `Bool` (value 0 or 1) or `Uint`.
    Expr(Expr),
}

impl Value {
    /// The number of bits of the value, or the reason the value is refused.
    pub fn width(&self, num_clbits: usize, vars: &[VarDecl]) -> Result<u8, IrError> {
        match self {
            Value::Register(clbits) => {
                check_clbits(clbits, num_clbits)?;
                Ok(clbits.len() as u8)
            }
            Value::Expr(e) => match e.ty(num_clbits, vars)? {
                ClassicalType::Float => Err(type_error(
                    "a switch value is a bool or a uint, got float[64] (cast it explicitly)"
                        .to_string(),
                )),
                ty => Ok(ty.width()),
            },
        }
    }

    /// Reads the value on `env`.
    pub fn eval(&self, env: &Env<'_>) -> Result<u64, EvalError> {
        match self {
            Value::Register(clbits) => Ok(clbits
                .iter()
                .enumerate()
                .fold(0, |v, (i, &c)| v | (u64::from(env.register[c]) << i))),
            Value::Expr(e) => e.eval(env),
        }
    }
}
