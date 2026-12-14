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
}

impl ClassicalType {
    /// The number of bits: 1 for `Bool`.
    pub fn width(self) -> u8 {
        match self {
            ClassicalType::Bool => 1,
            ClassicalType::Uint(n) => n,
        }
    }

    /// True for `Bool` and for a `Uint` of 1 to 64 bits.
    pub fn is_valid(self) -> bool {
        matches!(self, ClassicalType::Bool) || (1..=64).contains(&self.width())
    }

    /// True when `value` is a value of this type (`Bool` holds 0 and 1).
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
/// - A cast changes between `Bool` and `Uint(n)` and between `Uint` widths.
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
                Ok(match op {
                    UnaryOp::BitNot => ty,
                    UnaryOp::LogicNot => ClassicalType::Bool,
                })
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
                }
            }
            Expr::Binary(op, lhs, rhs) => eval_binary(*op, lhs, rhs, env)?,
            Expr::Cast(ty, operand) => {
                let (_, v) = operand.eval_typed(env)?;
                match ty {
                    ClassicalType::Bool => (*ty, u64::from(v != 0)),
                    ClassicalType::Uint(_) => (*ty, v & ty.mask()),
                }
            }
        })
    }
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
    /// A `Div` met a zero divisor.
    DivisionByZero,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::DivisionByZero => write!(f, "division by zero"),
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

/// What a [`Op::Store`](crate::Op::Store) writes to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    Var(Var),
    /// One clbit, a `Bool`; a classical write, no readout error applies to it.
    Clbit(Clbit),
    /// A register of clbits, a `Uint` of its length: the value's low bits, bit `i` into
    /// `clbits[i]`.
    Register(Vec<Clbit>),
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
        }
    }
}

/// True when a value of type `value` can be stored into `target` with no cast: `Bool`
/// into `Bool`, `Uint(m)` into `Uint(n)` with `m <= n`.
pub(crate) fn store_accepts(target: ClassicalType, value: ClassicalType) -> bool {
    match (target, value) {
        (ClassicalType::Bool, ClassicalType::Bool) => true,
        (ClassicalType::Uint(n), ClassicalType::Uint(m)) => m <= n,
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
            Value::Expr(e) => Ok(e.ty(num_clbits, vars)?.width()),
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
