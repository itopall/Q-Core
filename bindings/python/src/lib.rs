//! Python module `qcore`: build circuits, bind parameters, simulate, sample and
//! compute expectation values from Python.
//!
//! Observables cross the boundary as lists of terms: dense `(label, coefficient)`
//! pairs with Qiskit label order (rightmost character is qubit 0), or sparse
//! `(letters, qubits, coefficient)` triples whose `k`-th letter acts on `qubits[k]`
//! (Qiskit's `SparsePauliOp.from_sparse_list` order). Amplitudes, probabilities
//! and sampled indices come back as one-dimensional NumPy arrays (`complex128`,
//! `float64`, `int64`); density matrices as `(2**n, 2**n)` `complex128` arrays.

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyList};
use qcore_director::register;
use qcore_ir::{
    Angle, BinaryOp, Case, Circuit, ClassicalType, Condition, Expr, Gate, IrError, LoopRange,
    Observable, Op, Target, TimeUnit, UnaryOp, Value, Var, VarDecl,
};
use qcore_rt::optimize::{
    Adam, Bounds, CmaEs, Cobyla, Constraints, Evaluation, GradientDescent, Icans, Lbfgs, LbfgsB,
    LineSearch, NelderMead, Newton, NewtonCg, OptimizeError, Optimizer, QnSpsa, Qng, Request, Spsa,
    SpsaCalibration, StopReason, TrustNcg,
};
use qcore_rt::MetricApprox;
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, MpsOptions, NoiseModel,
    PauliChannel, QuantumError, ReadoutError, SimOptions, StabilizerBackend, StateVector,
    StateVectorBackend, TruncationReport, TwoQubitKrausChannel,
};
use std::collections::BTreeMap;
use std::fmt::Display;
use std::sync::{Arc, Mutex, PoisonError};

fn value_error(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A circuit parameter: the angle `coeff × values[index]` once bound.
#[pyclass(name = "Param", module = "qcore", frozen)]
#[derive(Clone, Copy)]
struct PyParam {
    /// The parameter's position in the `values` list given to `Circuit.bind`.
    #[pyo3(get)]
    index: usize,
    /// The factor that multiplies the bound value.
    #[pyo3(get)]
    coeff: f64,
}

#[pymethods]
impl PyParam {
    #[new]
    #[pyo3(signature = (index, coeff = 1.0))]
    fn new(index: usize, coeff: f64) -> Self {
        Self { index, coeff }
    }

    fn __mul__(&self, k: f64) -> Self {
        Self {
            index: self.index,
            coeff: self.coeff * k,
        }
    }

    fn __rmul__(&self, k: f64) -> Self {
        self.__mul__(k)
    }

    fn __neg__(&self) -> Self {
        self.__mul__(-1.0)
    }

    fn __repr__(&self) -> String {
        format!("Param({}, coeff={})", self.index, self.coeff)
    }
}

/// A `for` loop's value in a gate angle: `offset + coeff × v`, `v` the current value of
/// the loop `up` levels out from the gate (0 the innermost loop; `while` loops do not
/// count). Build it like a `Param` (`0.1 + 0.3 * qcore.LoopVar()`) and give it to a
/// gate in a loop body (`Circuit.loop_body`); the circuit that holds the loop refuses
/// it with `ValueError` when no loop is that far out. Each iteration binds it to a
/// number when the gate runs (one multiply, one add), so a run is the unrolled circuit.
/// A sum of a loop variable and a `Param` is two gates (`rx(p)` then `rx(LoopVar())`).
#[pyclass(name = "LoopVar", module = "qcore", frozen)]
#[derive(Clone, Copy)]
struct PyLoopVar {
    /// How many `for` loops out the loop is (0 the innermost).
    #[pyo3(get)]
    up: u8,
    /// The factor that multiplies the loop value.
    #[pyo3(get)]
    coeff: f64,
    /// The constant added to the product.
    #[pyo3(get)]
    offset: f64,
}

#[pymethods]
impl PyLoopVar {
    #[new]
    #[pyo3(signature = (up = 0, coeff = 1.0, offset = 0.0))]
    fn new(up: u8, coeff: f64, offset: f64) -> Self {
        Self { up, coeff, offset }
    }

    fn __mul__(&self, k: f64) -> Self {
        Self {
            up: self.up,
            coeff: self.coeff * k,
            offset: self.offset * k,
        }
    }

    fn __rmul__(&self, k: f64) -> Self {
        self.__mul__(k)
    }

    fn __add__(&self, k: f64) -> Self {
        Self {
            offset: self.offset + k,
            ..*self
        }
    }

    fn __radd__(&self, k: f64) -> Self {
        self.__add__(k)
    }

    fn __sub__(&self, k: f64) -> Self {
        self.__add__(-k)
    }

    fn __rsub__(&self, k: f64) -> Self {
        self.__neg__().__add__(k)
    }

    fn __neg__(&self) -> Self {
        self.__mul__(-1.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "LoopVar(up={}, coeff={}, offset={})",
            self.up, self.coeff, self.offset
        )
    }
}

/// A classical expression over clbits, registers, variables, integer and float
/// literals, for `Circuit.store` and for `if_else` / `while_loop` conditions and
/// `switch` values.
///
/// Build one with the Python operators on a `Var` or another `Expr` (`n + 1`,
/// `a & b`, `~a`, `-x`, `a << 1`, `n < 3`, `n == 3`, `u[k]` for bit `k` of a `uint`;
/// `/` and `//` both divide: IEEE division on floats, integer division on `uint`s) or
/// with the Qiskit-named constructors, reached as `qcore.expr` (`expr.add(n, 1)`,
/// `expr.logic_and(a, b)`, `expr.equal(n, 3)`). An `int` in an expression is a literal
/// of the narrowest `uint` that holds it and a `float` a `float[64]` literal (a float
/// and a `uint` do not mix without `expr.cast`); a clbit is `expr.clbit(i)` and a
/// register `expr.register([i, j])`. Types are checked when the expression reaches the circuit
/// (`store`, `if_else`, `while_loop`, `switch`), which raises `ValueError` for what
/// Qiskit refuses. Every comparison, `==` and `!=` included, builds an expression, so an
/// `Expr` has no truth value and no hash: `and`, `or`, `not`, `if`, `in` and chained
/// comparisons raise `TypeError`; use `expr.logic_and`, `expr.logic_or` and
/// `expr.logic_not`. Compare two expressions structurally with `repr`.
#[pyclass(name = "Expr", module = "qcore", frozen, subclass)]
#[derive(Clone)]
struct PyExpr {
    inner: Expr,
}

/// Parses `"bool"`, `"uint[n]"` (n from 1 to 64) or `"float"` (also `"float[64]"`).
fn parse_type(text: &str) -> PyResult<ClassicalType> {
    let shape = || {
        value_error(format!(
            "a classical type is \"bool\", \"uint[n]\" with n from 1 to 64, or \"float\", got {text:?}"
        ))
    };
    if text == "bool" {
        return Ok(ClassicalType::Bool);
    }
    if text == "float" || text == "float[64]" {
        return Ok(ClassicalType::Float);
    }
    let width = text
        .strip_prefix("uint[")
        .and_then(|rest| rest.strip_suffix(']'))
        .and_then(|digits| digits.parse::<u8>().ok())
        .ok_or_else(shape)?;
    let ty = ClassicalType::Uint(width);
    if ty.is_valid() {
        Ok(ty)
    } else {
        Err(shape())
    }
}

/// An expression from a `Var`, an `Expr`, a `bool`, a non-negative `int` or a `float`.
fn to_expr(obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Ok(e.inner.clone());
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Expr::bool(b.is_true()));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(Expr::float(f.value()));
    }
    if let Ok(v) = obj.extract::<u64>() {
        return Ok(Expr::uint(v));
    }
    Err(value_error(
        "an expression operand must be a qcore.Expr or Var, a bool, a non-negative int below 2**64, or a float",
    ))
}

/// `lhs <op> rhs` (or `rhs <op> lhs` when `reflected`), or `NotImplemented` when `other`
/// is not an expression operand, so Python tries the other side.
fn operate(
    py: Python<'_>,
    op: BinaryOp,
    this: &Expr,
    other: &Bound<'_, PyAny>,
    reflected: bool,
) -> PyResult<Py<PyAny>> {
    let Ok(other) = to_expr(other) else {
        return Ok(py.NotImplemented());
    };
    let (lhs, rhs) = if reflected {
        (other, this.clone())
    } else {
        (this.clone(), other)
    };
    Ok(Py::new(
        py,
        PyExpr {
            inner: Expr::binary(op, lhs, rhs),
        },
    )?
    .into_any())
}

fn binary_expr(op: BinaryOp, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr {
        inner: Expr::binary(op, to_expr(a)?, to_expr(b)?),
    })
}

#[pymethods]
impl PyExpr {
    /// Lifts a `Var`, `Expr`, `bool` or non-negative `int` to an expression. An `int` is a
    /// literal of the narrowest `uint` that holds it, or of the width in `ty`
    /// (`"uint[n]"`, which must hold the value); `ty` may also be `"bool"` for a `bool`.
    #[staticmethod]
    #[pyo3(signature = (value, ty = None))]
    fn lift(value: &Bound<'_, PyAny>, ty: Option<&str>) -> PyResult<PyExpr> {
        let Some(ty) = ty else {
            return Ok(PyExpr {
                inner: to_expr(value)?,
            });
        };
        let ty = parse_type(ty)?;
        let literal = match (to_expr(value)?, ty) {
            (Expr::Literal { value: v, .. }, ClassicalType::Uint(width))
                if !value.is_instance_of::<PyBool>() =>
            {
                Expr::uint_of(width, v)
            }
            (Expr::Literal { ty: ClassicalType::Bool, value: v }, ClassicalType::Bool) => {
                Expr::bool(v != 0)
            }
            _ => {
                return Err(value_error(format!(
                    "cannot lift this value to {ty}: give an int for a uint type and a bool for \"bool\""
                )))
            }
        };
        Ok(PyExpr { inner: literal })
    }

    /// The `bool` read of clbit `index`.
    #[staticmethod]
    fn clbit(index: usize) -> PyExpr {
        PyExpr {
            inner: Expr::clbit(index),
        }
    }

    /// The `uint` read of the register `clbits` (1 to 64 distinct clbits; bit `k` of the
    /// value is `clbits[k]`).
    #[staticmethod]
    fn register(clbits: Vec<usize>) -> PyExpr {
        PyExpr {
            inner: Expr::register(clbits),
        }
    }

    /// Converts to `ty` (`"bool"`, `"uint[n]"` or `"float"`): `uint` to `bool` is
    /// "non-zero", `bool` to `uint` is 0 or 1, and a narrower `uint` keeps the low bits;
    /// a float to `bool` is "not 0.0" (NaN is true), a float to `uint[n]` truncates
    /// toward zero and fails the run with `ValueError` for NaN or a value that does not
    /// fit, and a `bool` or `uint` to `"float"` rounds to the nearest float.
    #[staticmethod]
    fn cast(operand: &Bound<'_, PyAny>, ty: &str) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::cast(parse_type(ty)?, to_expr(operand)?),
        })
    }

    /// Bitwise and: two `bool`s or two `uint`s.
    #[staticmethod]
    fn bit_and(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::BitAnd, a, b)
    }

    /// Bitwise or: two `bool`s or two `uint`s.
    #[staticmethod]
    fn bit_or(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::BitOr, a, b)
    }

    /// Bitwise exclusive or: two `bool`s or two `uint`s.
    #[staticmethod]
    fn bit_xor(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::BitXor, a, b)
    }

    /// Logical and, a `bool`; a `uint` operand counts as non-zero. Stops at a false left
    /// operand.
    #[staticmethod]
    fn logic_and(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::LogicAnd, a, b)
    }

    /// Logical or, a `bool`; a `uint` operand counts as non-zero. Stops at a true left
    /// operand.
    #[staticmethod]
    fn logic_or(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::LogicOr, a, b)
    }

    /// Equality of two `bool`s or two `uint`s, a `bool`.
    #[staticmethod]
    fn equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Eq, a, b)
    }

    /// Inequality of two `bool`s or two `uint`s, a `bool`.
    #[staticmethod]
    fn not_equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Ne, a, b)
    }

    /// `a < b` on two `uint`s (unsigned), a `bool`.
    #[staticmethod]
    fn less(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Lt, a, b)
    }

    /// `a <= b` on two `uint`s (unsigned), a `bool`.
    #[staticmethod]
    fn less_equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Le, a, b)
    }

    /// `a > b` on two `uint`s (unsigned), a `bool`.
    #[staticmethod]
    fn greater(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Gt, a, b)
    }

    /// `a >= b` on two `uint`s (unsigned), a `bool`.
    #[staticmethod]
    fn greater_equal(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Ge, a, b)
    }

    /// `a << b`: keeps the type of `a`, wraps modulo `2**n`, and a shift by `n` bits or
    /// more gives 0.
    #[staticmethod]
    fn shift_left(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Shl, a, b)
    }

    /// `a >> b`: logical, keeps the type of `a`, and a shift by `n` bits or more gives 0.
    #[staticmethod]
    fn shift_right(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Shr, a, b)
    }

    /// `a + b` on two `uint`s, wrapping modulo `2**n` of the wider operand.
    #[staticmethod]
    fn add(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Add, a, b)
    }

    /// `a - b` on two `uint`s, wrapping modulo `2**n` of the wider operand.
    #[staticmethod]
    fn sub(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Sub, a, b)
    }

    /// `a * b` on two `uint`s, wrapping modulo `2**n` of the wider operand.
    #[staticmethod]
    fn mul(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Mul, a, b)
    }

    /// `a // b` on two `uint`s, rounding toward zero; a zero divisor fails the run with
    /// `ValueError`.
    #[staticmethod]
    fn div(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        binary_expr(BinaryOp::Div, a, b)
    }

    /// Bitwise not of a `bool` or a `uint` (a `uint` flips its `n` bits).
    #[staticmethod]
    fn bit_not(operand: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::unary(UnaryOp::BitNot, to_expr(operand)?),
        })
    }

    /// Logical not, a `bool`; a `uint` operand counts as non-zero.
    #[staticmethod]
    fn logic_not(operand: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::unary(UnaryOp::LogicNot, to_expr(operand)?),
        })
    }

    /// `-x` of a float (a `bool` or `uint` cannot be negated).
    #[staticmethod]
    fn negate(operand: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::unary(UnaryOp::Negate, to_expr(operand)?),
        })
    }

    /// Bit `index` (0 the least significant) of the `uint` `target`, a `bool`; `index` is
    /// a `uint` expression. A literal index past the width is refused when the
    /// expression reaches the circuit, a computed one fails the run with `ValueError`.
    /// `target[index]` is the same. Bit `index` of a `Var` is also a store target.
    #[staticmethod]
    fn index(target: &Bound<'_, PyAny>, index: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::index(to_expr(target)?, to_expr(index)?),
        })
    }

    fn __and__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitAnd, &self.inner, other, false)
    }

    fn __rand__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitAnd, &self.inner, other, true)
    }

    fn __or__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitOr, &self.inner, other, false)
    }

    fn __ror__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitOr, &self.inner, other, true)
    }

    fn __xor__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitXor, &self.inner, other, false)
    }

    fn __rxor__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::BitXor, &self.inner, other, true)
    }

    fn __lshift__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Shl, &self.inner, other, false)
    }

    fn __rlshift__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Shl, &self.inner, other, true)
    }

    fn __rshift__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Shr, &self.inner, other, false)
    }

    fn __rrshift__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Shr, &self.inner, other, true)
    }

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Add, &self.inner, other, false)
    }

    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Add, &self.inner, other, true)
    }

    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Sub, &self.inner, other, false)
    }

    fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Sub, &self.inner, other, true)
    }

    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Mul, &self.inner, other, false)
    }

    fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Mul, &self.inner, other, true)
    }

    fn __floordiv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Div, &self.inner, other, false)
    }

    fn __rfloordiv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Div, &self.inner, other, true)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Div, &self.inner, other, false)
    }

    fn __rtruediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operate(py, BinaryOp::Div, &self.inner, other, true)
    }

    fn __invert__(&self) -> PyExpr {
        PyExpr {
            inner: Expr::unary(UnaryOp::BitNot, self.inner.clone()),
        }
    }

    fn __neg__(&self) -> PyExpr {
        PyExpr {
            inner: Expr::unary(UnaryOp::Negate, self.inner.clone()),
        }
    }

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr {
            inner: Expr::index(self.inner.clone(), to_expr(index)?),
        })
    }

    /// An `Expr` is not a sequence: `u[k]` reads one bit, but it has no length to
    /// iterate over.
    fn __iter__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "an Expr is not iterable: read one bit with u[k]",
        ))
    }

    /// The comparison operators build `bool` expressions (`==` and `!=` too).
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let binary = match op {
            CompareOp::Lt => BinaryOp::Lt,
            CompareOp::Le => BinaryOp::Le,
            CompareOp::Gt => BinaryOp::Gt,
            CompareOp::Ge => BinaryOp::Ge,
            CompareOp::Eq => BinaryOp::Eq,
            CompareOp::Ne => BinaryOp::Ne,
        };
        operate(py, binary, &self.inner, other, false)
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "an Expr has no truth value: use expr.logic_and / expr.logic_or / expr.logic_not instead of and / or / not, and build conditions for if_else / while_loop instead of testing them in Python",
        ))
    }

    fn __repr__(&self) -> String {
        format!("Expr({})", expr_text(&self.inner))
    }
}

/// A readable form of `expr` for `repr`: operators fully parenthesised, a variable as
/// `var<id>` (its index in `Circuit.vars`), a clbit as `clbit<i>`.
fn expr_text(expr: &Expr) -> String {
    match expr {
        Expr::Literal {
            ty: ClassicalType::Bool,
            value,
        } => (*value != 0).to_string(),
        Expr::Literal {
            ty: ClassicalType::Float,
            value,
        } => format!("{:?}", f64::from_bits(*value)),
        Expr::Literal { value, .. } => value.to_string(),
        Expr::Clbit(c) => format!("clbit{c}"),
        Expr::Register(clbits) => format!("register{clbits:?}"),
        Expr::Var(v) => format!("var{}", v.0),
        Expr::Unary(op, operand) => {
            let sign = match op {
                UnaryOp::BitNot => "~",
                UnaryOp::LogicNot => "!",
                UnaryOp::Negate => "-",
            };
            format!("{sign}{}", expr_text(operand))
        }
        Expr::Binary(op, lhs, rhs) => {
            let sign = match op {
                BinaryOp::BitAnd => "&",
                BinaryOp::BitOr => "|",
                BinaryOp::BitXor => "^",
                BinaryOp::LogicAnd => "&&",
                BinaryOp::LogicOr => "||",
                BinaryOp::Eq => "==",
                BinaryOp::Ne => "!=",
                BinaryOp::Lt => "<",
                BinaryOp::Le => "<=",
                BinaryOp::Gt => ">",
                BinaryOp::Ge => ">=",
                BinaryOp::Shl => "<<",
                BinaryOp::Shr => ">>",
                BinaryOp::Add => "+",
                BinaryOp::Sub => "-",
                BinaryOp::Mul => "*",
                BinaryOp::Div => "//",
            };
            format!("({} {sign} {})", expr_text(lhs), expr_text(rhs))
        }
        Expr::Cast(ty, operand) => format!("{ty}({})", expr_text(operand)),
        Expr::Index(target, index) => format!("{}[{}]", expr_text(target), expr_text(index)),
    }
}

/// A classical variable declared by `Circuit.var`: an `Expr` that reads it, and the
/// target `Circuit.store` writes (`v[k]` writes bit `k` of a `uint` one). `name`, `ty`
/// (`"bool"`, `"uint[n]"` or `"float[64]"`) and `init` (the value it holds when every run
/// starts) describe the declaration.
#[pyclass(name = "Var", module = "qcore", frozen, extends = PyExpr)]
struct PyVar {
    id: u32,
    name: String,
    ty: ClassicalType,
    init: u64,
}

#[pymethods]
impl PyVar {
    /// The variable's name.
    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    /// The variable's type, `"bool"`, `"uint[n]"` or `"float[64]"`.
    #[getter]
    fn ty(&self) -> String {
        self.ty.to_string()
    }

    /// The value the variable holds when a run starts: an `int` (0 or 1 for a `bool`),
    /// or a `float` for a float variable.
    #[getter]
    fn init(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        classical_value(py, self.ty, self.init)
    }

    fn __repr__(&self) -> String {
        let init = match self.ty {
            ClassicalType::Float => format!("{:?}", f64::from_bits(self.init)),
            _ => self.init.to_string(),
        };
        format!("Var({:?}, {}, init={init})", self.name, self.ty)
    }
}

/// A variable's stored bits as Python sees them: an `int`, or a `float` for a float.
fn classical_value(py: Python<'_>, ty: ClassicalType, bits: u64) -> PyResult<Py<PyAny>> {
    Ok(match ty {
        ClassicalType::Float => f64::from_bits(bits).into_pyobject(py)?.into_any().unbind(),
        _ => bits.into_pyobject(py)?.into_any().unbind(),
    })
}

/// The bits a Python value stores into a variable of type `ty`: a number (`int` or
/// `float`) for a float, a non-negative `int` (or `bool`) otherwise.
fn classical_bits(ty: ClassicalType, value: &Bound<'_, PyAny>) -> PyResult<u64> {
    match ty {
        ClassicalType::Float if !value.is_instance_of::<PyBool>() => value
            .extract::<f64>()
            .map(f64::to_bits)
            .map_err(|_| value_error("a float variable takes a float")),
        ClassicalType::Float => Err(value_error("a float variable takes a float")),
        _ if value.is_instance_of::<PyFloat>() => Err(value_error(format!(
            "a {ty} variable takes an int, not a float"
        ))),
        // A negative or too large int raises OverflowError, as a `u64` argument does.
        _ => value.extract::<u64>(),
    }
}

/// The Python object for variable `id` of a circuit that declares `decl`.
fn var_object(py: Python<'_>, id: usize, decl: &VarDecl) -> PyResult<Py<PyVar>> {
    let base = PyExpr {
        inner: Expr::var(Var(id as u32)),
    };
    let var = PyVar {
        id: id as u32,
        name: decl.name.clone(),
        ty: decl.ty,
        init: decl.init,
    };
    Py::new(py, PyClassInitializer::from(base).add_subclass(var))
}

/// A store target: a `Var`, bit `v[k]` of a `uint` `Var`, a clbit index, or a list of
/// clbits (a register).
fn to_target(obj: &Bound<'_, PyAny>) -> PyResult<Target> {
    if let Ok(v) = obj.extract::<PyRef<'_, PyVar>>() {
        return Ok(Target::Var(Var(v.id)));
    }
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return match &e.inner {
            Expr::Index(target, k) => match **target {
                Expr::Var(v) => Ok(Target::Index(v, (**k).clone())),
                _ => Err(value_error(
                    "a store into one bit needs a Var: v[k] with v from Circuit.var",
                )),
            },
            _ => Err(value_error(
                "a store target must be a qcore.Var, v[k] of a Var, a clbit index, or a list of clbits",
            )),
        };
    }
    if let Ok(clbit) = obj.extract::<usize>() {
        return Ok(Target::Clbit(clbit));
    }
    obj.extract::<Vec<usize>>()
        .map(Target::Register)
        .map_err(|_| {
            value_error(
                "a store target must be a qcore.Var, v[k] of a Var, a clbit index, or a list of clbits",
            )
        })
}

/// Accepts a float, a `Param` or a `LoopVar`.
fn to_angle(obj: &Bound<'_, PyAny>) -> PyResult<Angle> {
    if let Ok(p) = obj.extract::<PyRef<'_, PyParam>>() {
        return Ok(Angle::Param {
            index: p.index,
            coeff: p.coeff,
        });
    }
    if let Ok(l) = obj.extract::<PyRef<'_, PyLoopVar>>() {
        return Ok(Angle::Loop {
            up: l.up,
            coeff: l.coeff,
            offset: l.offset,
        });
    }
    obj.extract::<f64>()
        .map(Angle::Value)
        .map_err(|_| value_error("angle must be a float, a qcore.Param or a qcore.LoopVar"))
}

/// Accepts `(clbit, value)` (`value` a bool, or 0 or 1) or `(clbits, value)` with an
/// integer `value` whose bit `k` is compared with `clbits[k]`, or a `bool` expression.
fn to_condition(obj: &Bound<'_, PyAny>) -> PyResult<Condition> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Ok(Condition::expr(e.inner.clone()));
    }
    let shape = "condition must be (clbit, value), ([clbits], value) or an Expr";
    let (target, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
        obj.extract().map_err(|_| value_error(shape))?;
    let value = value
        .extract::<u64>()
        .map_err(|_| value_error("condition value must be a bool or a non-negative int"))?;
    if let Ok(clbit) = target.extract::<usize>() {
        if value > 1 {
            return Err(value_error(format!(
                "a one-clbit condition compares with 0 or 1, got {value}"
            )));
        }
        return Ok(Condition::bit(clbit, value == 1));
    }
    let clbits = target
        .extract::<Vec<usize>>()
        .map_err(|_| value_error(shape))?;
    Ok(Condition::register(clbits, value))
}

/// Accepts a Python `range` or a `(start, stop, step)` tuple.
fn to_loop_range(obj: &Bound<'_, PyAny>) -> PyResult<LoopRange> {
    let shape = "range must be a Python range or a (start, stop, step) tuple";
    let range_type = obj.py().import("builtins")?.getattr("range")?;
    if obj.is_instance(&range_type)? {
        let start = obj
            .getattr("start")?
            .extract::<i64>()
            .map_err(|_| value_error("range start does not fit in a 64-bit signed integer"))?;
        let stop = obj
            .getattr("stop")?
            .extract::<i64>()
            .map_err(|_| value_error("range stop does not fit in a 64-bit signed integer"))?;
        let step = obj
            .getattr("step")?
            .extract::<i64>()
            .map_err(|_| value_error("range step does not fit in a 64-bit signed integer"))?;
        return Ok(LoopRange { start, stop, step });
    }
    let (start, stop, step): (i64, i64, i64) = obj.extract().map_err(|_| value_error(shape))?;
    Ok(LoopRange { start, stop, step })
}

/// A quantum circuit on `num_qubits` qubits and `num_clbits` classical bits.
#[pyclass(name = "Circuit", module = "qcore")]
#[derive(Clone)]
struct PyCircuit {
    inner: Circuit,
}

impl PyCircuit {
    /// Runs one builder call and maps its error to `ValueError`.
    fn apply(
        &mut self,
        f: impl for<'a> FnOnce(&'a mut Circuit) -> Result<&'a mut Circuit, IrError>,
    ) -> PyResult<()> {
        f(&mut self.inner).map(|_| ()).map_err(value_error)
    }

    /// Ensures a block body has the same qubit and clbit counts as this circuit.
    fn check_body(&self, body: &PyCircuit) -> PyResult<()> {
        let (n, m) = (self.inner.num_qubits(), self.inner.num_clbits());
        if (body.inner.num_qubits(), body.inner.num_clbits()) != (n, m) {
            return Err(value_error(format!(
                "a body needs this circuit's {n} qubits and {m} clbits, got {} and {}",
                body.inner.num_qubits(),
                body.inner.num_clbits()
            )));
        }
        // A body may declare fewer variables than this circuit (it uses none of the
        // rest), but the ones it declares must be this circuit's first ones.
        if !self.inner.vars().starts_with(body.inner.vars()) {
            return Err(value_error(
                "a body's variables must be this circuit's: build it with Circuit.body()",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl PyCircuit {
    #[new]
    #[pyo3(signature = (num_qubits, num_clbits = 0))]
    fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            inner: Circuit::new(num_qubits, num_clbits),
        }
    }

    /// An empty circuit meant as the body of a `while_loop` or `for_loop`: its top level
    /// counts as inside a loop, so `break_loop` and `continue_loop` are accepted there.
    /// Running it on its own with a top-level jump raises `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (num_qubits, num_clbits = 0))]
    fn loop_body(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            inner: Circuit::loop_body(num_qubits, num_clbits),
        }
    }

    /// An empty circuit with this circuit's qubit and clbit counts and variables, to
    /// build a block body (`if_else`, `while_loop`, `switch`) that reads or stores
    /// variables. With `loop_body=True` it is also a `Circuit.loop_body`.
    #[pyo3(signature = (loop_body = false))]
    fn body(&self, loop_body: bool) -> PyResult<Self> {
        let (n, m) = (self.inner.num_qubits(), self.inner.num_clbits());
        let mut inner = if loop_body {
            Circuit::loop_body(n, m)
        } else {
            Circuit::new(n, m)
        };
        for decl in self.inner.vars() {
            inner
                .declare_var(decl.name.clone(), decl.ty, decl.init)
                .map_err(value_error)?;
        }
        Ok(Self { inner })
    }

    /// Declares a classical variable of type `ty` (`"bool"`, `"uint[n]"` with n from 1 to
    /// 64, or `"float"`, a 64-bit IEEE float) that holds `init` when every run (and every
    /// `Session.apply`, unless the session shares it: `Session.share`) starts, and
    /// returns it. `init` is an `int` for a `bool` or `uint` and any number but NaN for a
    /// float. Names are distinct, and a variable belongs to the whole circuit.
    /// Declare it before building the ops that use it; bodies take it from
    /// `Circuit.body()`.
    #[pyo3(signature = (name, ty, init = None))]
    fn var(
        &mut self,
        py: Python<'_>,
        name: String,
        ty: &str,
        init: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyVar>> {
        let ty = parse_type(ty)?;
        let init = match init {
            Some(value) => classical_bits(ty, value)?,
            None if ty == ClassicalType::Float => 0.0f64.to_bits(),
            None => 0,
        };
        let id = self
            .inner
            .declare_var(name, ty, init)
            .map_err(value_error)?;
        var_object(py, id.0 as usize, &self.inner.vars()[id.0 as usize])
    }

    /// The declared variables, in declaration order.
    #[getter]
    fn vars(&self, py: Python<'_>) -> PyResult<Vec<Py<PyVar>>> {
        self.inner
            .vars()
            .iter()
            .enumerate()
            .map(|(id, decl)| var_object(py, id, decl))
            .collect()
    }

    /// Evaluates `value` (an `Expr`, `Var`, `bool`, `int` or `float`) and writes it to
    /// `target`: a `Var`, bit `v[k]` of a `uint` `Var` (a `bool` value; the other bits
    /// stay), a clbit index (a `bool` value; a classical write, so no readout error
    /// applies to it) or a list of clbits (a `uint` value's low bits, bit `k` into
    /// `target[k]`). The value's type must fit the target's without a cast.
    fn store(&mut self, target: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let target = to_target(target)?;
        let value = to_expr(value)?;
        self.apply(|c| c.store(target, value))
    }

    /// True for a circuit made with `Circuit.loop_body`.
    #[getter]
    fn is_loop_body(&self) -> bool {
        self.inner.is_loop_body()
    }

    /// The number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// The number of classical bits.
    #[getter]
    fn num_clbits(&self) -> usize {
        self.inner.num_clbits()
    }

    /// The number of parameters: one more than the largest `Param` index used, or 0
    /// for a fully numeric circuit.
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    fn __len__(&self) -> usize {
        self.inner.ops().len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Circuit(num_qubits={}, num_clbits={}, num_params={}, ops={})",
            self.inner.num_qubits(),
            self.inner.num_clbits(),
            self.inner.num_params(),
            self.inner.ops().len()
        )
    }

    /// The identity on qubit `q`: it changes no state, but a noise rule naming `"id"` adds
    /// its errors there (the idle-noise hook).
    fn id(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.id(q))
    }

    /// Pauli X (bit flip) on qubit `q`.
    fn x(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.x(q))
    }

    /// Pauli Y on qubit `q`.
    fn y(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.y(q))
    }

    /// Pauli Z (phase flip) on qubit `q`.
    fn z(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.z(q))
    }

    /// Hadamard on qubit `q`.
    fn h(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.h(q))
    }

    /// S gate, `diag(1, i)`, on qubit `q`.
    fn s(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.s(q))
    }

    /// Inverse of `s`, `diag(1, -i)`, on qubit `q`.
    fn sdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Sdg, q))
    }

    /// T gate, `diag(1, e^{iπ/4})`, on qubit `q`.
    fn t(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.t(q))
    }

    /// Inverse of `t`, `diag(1, e^{-iπ/4})`, on qubit `q`.
    fn tdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Tdg, q))
    }

    /// Rotation `exp(-iθX/2)` by `theta` (a number or a `Param`) on qubit `q`.
    fn rx(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rx(a, q))
    }

    /// Rotation `exp(-iθY/2)` by `theta` (a number or a `Param`) on qubit `q`.
    fn ry(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.ry(a, q))
    }

    /// Rotation `Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})` by `theta` (a number or a `Param`)
    /// on qubit `q`.
    fn rz(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rz(a, q))
    }

    /// Phase gate `diag(1, e^{iλ})` with angle `lam` (a number or a `Param`) on qubit `q`.
    fn p(&mut self, lam: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(lam)?;
        self.apply(|c| c.p(a, q))
    }

    /// Controlled-X (CNOT) with `control` and `target` qubits.
    fn cx(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.apply(|c| c.cx(control, target))
    }

    /// Controlled-Z on qubits `a` and `b` (symmetric).
    fn cz(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.cz(a, b))
    }

    /// Swaps qubits `a` and `b`.
    fn swap(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.swap(a, b))
    }

    /// Two-qubit rotation `exp(-iθ Z⊗Z/2)` by `theta` (a number or a `Param`) on qubits
    /// `a` and `b`.
    fn rzz(&mut self, theta: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(theta)?;
        self.apply(|c| c.rzz(angle, a, b))
    }

    /// Controlled phase: multiplies the `|11⟩` amplitude of qubits `a` and `b` by `e^{iλ}`,
    /// with `lam` a number or a `Param`.
    fn cp(&mut self, lam: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(lam)?;
        self.apply(|c| c.cp(angle, a, b))
    }

    /// Multi-controlled Z: flips the sign of the amplitudes where every qubit in
    /// `qubits` is 1.
    fn mcz(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        self.apply(|c| c.mcz(&qubits))
    }

    /// Measures `qubit` into classical bit `clbit`.
    fn measure(&mut self, qubit: usize, clbit: usize) -> PyResult<()> {
        self.apply(|c| c.measure(qubit, clbit))
    }

    /// Measures every qubit `i` into classical bit `i`; the circuit needs at least as many
    /// classical bits as qubits.
    fn measure_all(&mut self) -> PyResult<()> {
        self.apply(|c| c.measure_all())
    }

    /// Resets qubit `q` to |0⟩ (a mid-circuit operation, not a unitary).
    fn reset(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.reset(q))
    }

    /// Waits `duration` in `unit` (`"dt"`, `"ns"`, `"us"`, `"ms"` or `"s"`; an integer for
    /// `"dt"`) on qubit `q`, as Qiskit's `delay`: the identity unless a noise model
    /// attaches errors to `"delay"` or relaxation over its duration.
    #[pyo3(signature = (duration, q, unit = "dt"))]
    fn delay(&mut self, duration: f64, q: usize, unit: &str) -> PyResult<()> {
        let unit = TimeUnit::from_name(unit).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown delay unit {unit:?}: use dt, ns, us, ms or s"
            ))
        })?;
        self.apply(|c| c.delay(duration, unit, q))
    }

    /// Runs `then_body` when `condition` holds on the classical bits at this point, else
    /// `else_body` (if given). `condition` is `(clbit, value)` with `value` a bool (or 0
    /// or 1), or `(clbits, value)` with an int whose bit `k` is compared with
    /// `clbits[k]`, as Qiskit's `if_test`, or a `bool` `Expr` over clbits and variables
    /// (`n < 3`, `expr.logic_and(a, b)`). The bodies are circuits with this circuit's
    /// qubit and clbit counts (build one that uses variables with `Circuit.body()`);
    /// their `Param`s share this circuit's indices, and they may measure and hold further
    /// blocks. A clbit never measured reads 0. In a circuit with blocks, readout errors
    /// act when each bit is measured, so a condition reads the bit as read.
    #[pyo3(signature = (condition, then_body, else_body = None))]
    fn if_else(
        &mut self,
        condition: &Bound<'_, PyAny>,
        then_body: &PyCircuit,
        else_body: Option<&PyCircuit>,
    ) -> PyResult<()> {
        let condition = to_condition(condition)?;
        for body in std::iter::once(then_body).chain(else_body) {
            self.check_body(body)?;
        }
        let then_ops = then_body.inner.ops().to_vec();
        let else_ops = else_body.map_or_else(Vec::new, |b| b.inner.ops().to_vec());
        self.apply(|c| c.if_else(condition, then_ops, else_ops))
    }

    /// Runs `body` while `condition` holds on the classical bits, checking it before
    /// every iteration. `condition` is as in `if_else`; `body` has this circuit's qubit
    /// and clbit counts and may hold `break_loop` and `continue_loop` (build it with
    /// `Circuit.loop_body`). A run raises `ValueError` if one loop entry exceeds the
    /// simulator's iteration limit.
    fn while_loop(&mut self, condition: &Bound<'_, PyAny>, body: &PyCircuit) -> PyResult<()> {
        let condition = to_condition(condition)?;
        self.check_body(body)?;
        self.apply(|c| c.while_loop(condition, body.inner.ops().to_vec()))
    }

    /// Runs `body` once per value of `range` (a Python `range` or a `(start, stop, step)`
    /// tuple). A gate angle in `body` reads the loop's value through `qcore.LoopVar`
    /// (`body.ry(0.1 + 0.3 * qcore.LoopVar(), 0)`). `body` has this circuit's qubit and
    /// clbit counts and may hold `break_loop` and `continue_loop` (build it with
    /// `Circuit.loop_body`).
    fn for_loop(&mut self, range: &Bound<'_, PyAny>, body: &PyCircuit) -> PyResult<()> {
        let range = to_loop_range(range)?;
        self.check_body(body)?;
        self.apply(|c| c.for_loop(range, body.inner.ops().to_vec()))
    }

    /// Reads the register `clbits` (a list; bit `k` of the value is `clbits[k]`) or an
    /// `Expr` (a `bool`, 0 or 1, or a `uint`) and runs the first `(values, body)` in
    /// `cases` whose `values` list contains that value, else `default` (if given). Every
    /// body has this circuit's qubit and clbit counts (and, for variables,
    /// `Circuit.body()`).
    #[pyo3(signature = (clbits, cases, default = None))]
    fn switch(
        &mut self,
        clbits: &Bound<'_, PyAny>,
        cases: Vec<(Vec<u64>, PyRef<'_, PyCircuit>)>,
        default: Option<&PyCircuit>,
    ) -> PyResult<()> {
        for (_, body) in &cases {
            self.check_body(body)?;
        }
        if let Some(d) = default {
            self.check_body(d)?;
        }
        let cases = cases
            .into_iter()
            .map(|(values, body)| Case::new(values, body.inner.ops().to_vec()))
            .collect();
        let default_ops = default.map_or_else(Vec::new, |b| b.inner.ops().to_vec());
        let value = if let Ok(e) = clbits.extract::<PyRef<'_, PyExpr>>() {
            Value::Expr(e.inner.clone())
        } else {
            Value::Register(
                clbits
                    .extract::<Vec<usize>>()
                    .map_err(|_| value_error("a switch reads a list of clbits or a qcore.Expr"))?,
            )
        };
        self.apply(|c| c.switch_on(value, cases, default_ops))
    }

    /// Leaves the innermost enclosing `while_loop` or `for_loop`. Valid only inside a
    /// circuit built with `Circuit.loop_body` (otherwise raises `ValueError`).
    fn break_loop(&mut self) -> PyResult<()> {
        self.apply(|c| c.push(Op::Break))
    }

    /// Ends the current iteration of the innermost enclosing `while_loop` or `for_loop`.
    /// Valid only inside a circuit built with `Circuit.loop_body` (otherwise raises
    /// `ValueError`).
    fn continue_loop(&mut self) -> PyResult<()> {
        self.apply(|c| c.push(Op::Continue))
    }

    /// A new circuit with every `Param(i)` replaced by `values[i]`.
    fn bind(&self, values: Vec<f64>) -> PyResult<Self> {
        self.inner
            .bind(&values)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// OpenQASM 3 text (`stdgates.inc` names, registers `q` and `c`).
    fn to_qasm3(&self) -> PyResult<String> {
        qcore_qasm::to_qasm3(&self.inner).map_err(value_error)
    }
}

/// Parses OpenQASM 3 in Q-Core's subset, e.g. the output of `qiskit.qasm3.dumps`.
#[pyfunction]
fn from_qasm3(text: &str) -> PyResult<PyCircuit> {
    qcore_qasm::parse(text)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Execution switches shared by `statevector` and `expectation`.
///
/// `fuse` merges consecutive single-qubit gates; with it, `fuse_two_qubit` also merges
/// gates on the same pair of qubits; `parallel` allows multi-threaded kernels on large
/// registers (thread count via `RAYON_NUM_THREADS`); `simd` allows the AVX2 build of
/// the arithmetic loops; `block_qubits` sets the cache-blocking chunk size; `remap`
/// lets blocking move high qubits into the chunk with swap passes on large registers
/// (results are bit-identical for every value of `simd`, `block_qubits` and `remap`).
#[derive(Clone, Copy)]
struct Switches {
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    /// `None`: the default chunk size; `Some(0)`: no cache blocking.
    block_qubits: Option<usize>,
    remap: bool,
}

fn sim_options(s: Switches) -> SimOptions {
    SimOptions {
        fuse: s.fuse,
        fuse_two_qubit: s.fuse_two_qubit,
        parallel_min_qubits: if s.parallel {
            SimOptions::default().parallel_min_qubits
        } else {
            usize::MAX
        },
        simd: s.simd,
        block_qubits: s.block_qubits.unwrap_or(SimOptions::default().block_qubits),
        remap_min_qubits: if s.remap {
            SimOptions::default().remap_min_qubits
        } else {
            usize::MAX
        },
        ..SimOptions::default()
    }
}

fn simulate(circuit: &PyCircuit, s: Switches) -> PyResult<StateVector> {
    StateVector::from_circuit_with(&circuit.inner, sim_options(s)).map_err(value_error)
}

/// A row-major `dim × dim` matrix as a 2-D NumPy array.
fn square<'py>(py: Python<'py>, m: &[Complex64]) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    // `m` has 4^n entries, so its square root is exact.
    let dim = 1usize << (m.len().trailing_zeros() / 2);
    PyArray1::from_slice(py, m).reshape([dim, dim])
}

/// Density matrix of a bound circuit without measurements (resets are channels), as a
/// `(2**n, 2**n)` `complex128` array: `rho[r, c]` with qubit 0 = bit 0 of `r` and
/// `c`. With `noise`, every gate error is applied exactly as a channel (no
/// trajectories); readout errors do not change ρ. At most 14 qubits (4 GiB).
#[pyfunction]
#[pyo3(signature = (circuit, noise = None, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn density_matrix<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    noise: Option<&PyNoiseModel>,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    let mut dm =
        DensityMatrix::from_circuit_with(&circuit.inner, noise.map(|n| &n.inner), sim_options(s))
            .map_err(value_error)?;
    square(py, dm.matrix())
}

/// `outcome_average`'s result: the averaged ρ, the register probabilities, and the
/// probability mass dropped inside `while_loop` branches.
type OutcomeAverage<'py> = (Bound<'py, PyArray2<Complex64>>, BTreeMap<String, f64>, f64);

/// The exact output of a bound circuit with measurements, control flow and optional
/// `noise`, without sampling: `(rho, probabilities, dropped)`, where `rho` is the
/// density matrix averaged over every outcome (`(2**n, 2**n)` `complex128`, as
/// `density_matrix`), `probabilities` maps each final classical register (a bitstring,
/// highest clbit first, as `run`'s counts) to its probability, and `dropped` is the
/// total probability of paths dropped inside `while_loop` (0.0 without `while_loop`).
/// Gate errors act as channels and readout errors as branches. Walks every outcome
/// path: at most 14 qubits and `max_branches` paths (default 65 536), else `ValueError`.
#[pyfunction]
#[pyo3(signature = (circuit, noise = None, max_branches = None))]
fn outcome_average<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    noise: Option<&PyNoiseModel>,
    max_branches: Option<usize>,
) -> PyResult<OutcomeAverage<'py>> {
    let avg = DensityMatrix::outcome_average_with_limit(
        &circuit.inner,
        noise.map(|n| &n.inner),
        SimOptions::default(),
        max_branches.unwrap_or(DensityMatrix::DEFAULT_MAX_BRANCHES),
    )
    .map_err(value_error)?;
    let probabilities = avg
        .registers
        .iter()
        .map(|(bits, p)| {
            (
                bits.iter()
                    .rev()
                    .map(|&b| if b { '1' } else { '0' })
                    .collect(),
                *p,
            )
        })
        .collect();
    let mut rho = avg.rho;
    Ok((square(py, rho.matrix())?, probabilities, avg.dropped))
}

/// Final state vector of a bound circuit without measurements (qubit 0 = bit 0 of the
/// index), shape `(2**num_qubits,)`.
#[pyfunction]
#[pyo3(signature = (circuit, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn statevector<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    Ok(PyArray1::from_slice(py, simulate(circuit, s)?.amplitudes()))
}

/// MPS truncation options from Python's keyword arguments (Aer's defaults when unset).
fn mps_options(max_bond: Option<usize>, truncation_threshold: Option<f64>) -> MpsOptions {
    let default = MpsOptions::default();
    MpsOptions {
        max_bond,
        truncation_threshold: truncation_threshold.unwrap_or(default.truncation_threshold),
        ..default
    }
}

/// Rejects MPS-only keyword arguments for other methods, so they never pass silently.
fn check_mps_only(
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<()> {
    if method != "mps" && (max_bond.is_some() || truncation_threshold.is_some()) {
        return Err(PyValueError::new_err(
            "max_bond and truncation_threshold apply only to method=\"mps\"",
        ));
    }
    Ok(())
}

fn mps_backend(
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> MpsBackend {
    let b = MpsBackend::default().with_options(mps_options(max_bond, truncation_threshold));
    match noise {
        Some(n) => b.with_noise(n.inner.clone()),
        None => b,
    }
}

/// A truncation report as a dict with the fields of `qcore_sim::TruncationReport`.
fn report_dict<'py>(py: Python<'py>, r: &TruncationReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("discarded_weight", r.discarded_weight)?;
    d.set_item("fidelity_lower_bound", r.fidelity_lower_bound)?;
    d.set_item("max_bond", r.max_bond)?;
    d.set_item("truncations", r.truncations)?;
    Ok(d)
}

/// The backend `method` names, with `noise` attached.
fn backend_for(
    method: &str,
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<Box<dyn Backend>> {
    check_mps_only(method, max_bond, truncation_threshold)?;
    Ok(match method {
        "mps" => Box::new(mps_backend(noise, max_bond, truncation_threshold)),
        "statevector" => {
            let b = StateVectorBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        "stabilizer" => {
            let b = StabilizerBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        "density_matrix" => {
            let b = DensityMatrixBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method {other:?}: use \"statevector\", \"stabilizer\", \"mps\" or \"density_matrix\""
            )))
        }
    })
}

/// Samples `shots` runs; keys are bitstrings with the highest clbit first. With
/// `noise`, each shot samples its gate and readout errors (quantum trajectories).
/// `method` is `"statevector"` (any circuit, up to 24 qubits), `"stabilizer"`
/// (Clifford circuits, up to 10 000 qubits; Pauli and readout noise only), `"mps"`
/// (any circuit, up to 1024 qubits, fast while entanglement stays low; `max_bond` and
/// `truncation_threshold` set its truncation, see `run_mps`), `"density_matrix"`
/// (any circuit, up to 12 qubits; gate errors applied exactly as channels, terminal
/// measurements sampled once from ρ) or `"auto"` (the stabilizer, the state vector or
/// MPS, chosen from the circuit and the noise, see `run_auto`; never the density
/// matrix).
///
/// With `memory=True` it returns `(counts, bits)` instead: the same counts, and every
/// shot's register as a `(shots, num_clbits)` `uint8` array whose row `s` is shot `s`
/// in the order it was drawn and whose column `i` is clbit `i` (not reversed as in the
/// keys). A clbit no measurement wrote reads 0. The shots are the ones the counts tally,
/// so the same seed gives the same counts with or without `memory`.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, memory = false))]
#[allow(clippy::too_many_arguments)] // mirrors the Python keyword arguments
fn run<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    memory: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if !memory {
        let counts = if method == "auto" {
            check_mps_only(method, max_bond, truncation_threshold)?;
            run_auto(circuit, shots, seed, noise)?.0
        } else {
            let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
            let counts = qcore_rt::run_on(backend.as_ref(), &circuit.inner, shots, seed)
                .map_err(value_error)?;
            counts_dict(&counts)
        };
        return Ok(counts.into_pyobject(py)?.into_any());
    }
    let mem = if method == "auto" {
        check_mps_only(method, max_bond, truncation_threshold)?;
        qcore_rt::run_auto_memory(&circuit.inner, shots, seed, noise.map(|n| &n.inner))
            .map_err(value_error)?
            .memory
    } else {
        let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
        qcore_rt::run_memory_on(backend.as_ref(), &circuit.inner, shots, seed)
            .map_err(value_error)?
    };
    let bits: Vec<u8> = mem.as_slice().iter().map(|&b| u8::from(b)).collect();
    let bits = bits
        .into_pyarray(py)
        .reshape([mem.shots(), mem.num_clbits()])?;
    Ok((counts_dict(&mem.counts()), bits)
        .into_pyobject(py)?
        .into_any())
}

fn counts_dict(counts: &qcore_rt::Counts) -> BTreeMap<String, usize> {
    counts.iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

/// As `run(..., method="auto")`, and also returns the method that produced the counts
/// (`"stabilizer"`, `"statevector"` or `"mps"`). Running with that method and the same
/// seed and noise gives the same counts.
///
/// The choice: the stabilizer when every gate is Clifford and the noise has no Kraus
/// channel; the state vector up to 20 qubits; up to 24 qubits, MPS with its bond
/// dimension capped at `2 ** (n // 2 - 5)`, or the state vector if the cap is reached
/// (with gate noise, a cap first reached after the first shot is raised to 1.5 times
/// its value instead, as long as the shots stay cheaper than the state vector); above 24
/// qubits, MPS. A later Q-Core version may choose differently.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None))]
fn run_auto(
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
) -> PyResult<(BTreeMap<String, usize>, &'static str)> {
    let r = qcore_rt::run_auto(&circuit.inner, shots, seed, noise.map(|n| &n.inner))
        .map_err(value_error)?;
    let counts = r.counts.iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Ok((counts, r.method.as_str()))
}

/// As `run(..., method="mps")`, and also returns how much truncation the run needed:
/// a dict with `discarded_weight` (summed over cuts), `fidelity_lower_bound`,
/// `max_bond` (largest bond dimension reached) and `truncations` (cuts that dropped
/// anything), each the worst over the shots.
///
/// Truncation follows Aer: after each split, singular values are dropped while their
/// squared sum stays within `truncation_threshold` (default 1e-16) of the split's
/// weight, then at most `max_bond` (default: no cap) are kept.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None, max_bond = None, truncation_threshold = None))]
fn run_mps<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<(BTreeMap<String, usize>, Bound<'py, PyDict>)> {
    let backend = mps_backend(noise, max_bond, truncation_threshold);
    let (counts, report) =
        qcore_rt::run_mps(&backend, &circuit.inner, shots, seed).map_err(value_error)?;
    let counts = counts.iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Ok((counts, report_dict(py, &report)?))
}

/// Gate and readout errors for `run(..., noise=model)` and `Session(..., noise=model)`.
///
/// Every `add_*` call adds an error, as Aer's `add_all_qubit_quantum_error` /
/// `add_quantum_error`: without `gates` to every unitary gate with as many qubits as the
/// error (`cx`, `cz`, `swap`, `cp` for two; `mcphase`, a multi-controlled phase, for
/// three or more), with `gates` (Aer's names, e.g. `["h", "rz"]`, plus `"measure"`,
/// `"reset"` and `"delay"`) to those, and with `qubits` only where the op acts on exactly
/// those qubits, in order. A `delay` takes errors only when named, and thermal
/// relaxation over its duration from `add_delay_relaxation`. Errors on the same op compose in call order; errors with `qubits`
/// replace, on those qubits, the errors without. An error on `measure` acts before the
/// measurement. Ideal errors are ignored, as in Aer. Labels follow Qiskit: the rightmost
/// character acts on the gate's first qubit. A readout error flips measured bits, on
/// every qubit or on the qubits given.
#[pyclass(name = "NoiseModel", module = "qcore")]
#[derive(Clone, Default)]
struct PyNoiseModel {
    inner: NoiseModel,
}

impl PyNoiseModel {
    /// Adds `error` as a rule (no `gates`: every gate of its size; no `qubits`: any
    /// qubits), so calls compose in call order as in Aer.
    fn add(
        &mut self,
        error: QuantumError,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let names: Vec<&str> = gates.iter().flatten().map(String::as_str).collect();
        self.inner = self
            .inner
            .clone()
            .with_gate_error(error, &names, qubits.as_deref())
            .map_err(value_error)?;
        Ok(())
    }
}

/// A Kraus operator from nested rows (2×2 or 4×4).
fn kraus_matrix<const N: usize>(rows: &[Vec<Complex64>]) -> PyResult<[[Complex64; N]; N]> {
    let mut m = [[Complex64::new(0.0, 0.0); N]; N];
    if rows.len() != N || rows.iter().any(|r| r.len() != N) {
        return Err(PyValueError::new_err(
            "Kraus operators must all be 2x2 or all 4x4",
        ));
    }
    for (r, row) in rows.iter().enumerate() {
        m[r].copy_from_slice(row);
    }
    Ok(m)
}

#[pymethods]
impl PyNoiseModel {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Depolarizing error with probability `p` (Qiskit's convention) on `num_qubits`
    /// (1 to 8) qubits, after every gate of that size or the `gates` / `qubits` named.
    #[pyo3(signature = (p, num_qubits = 1, gates = None, qubits = None))]
    fn add_depolarizing(
        &mut self,
        p: f64,
        num_qubits: usize,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let c = PauliChannel::depolarizing(num_qubits, p).map_err(value_error)?;
        self.add(c.into(), gates, qubits)
    }

    /// Pauli error from `[(label, probability), ...]` (e.g. `[("X", 0.01), ("Z", 0.02)]`)
    /// after every gate on as many qubits as the labels have characters, or after the
    /// `gates` / `qubits` a rule names.
    #[pyo3(signature = (terms, gates = None, qubits = None))]
    fn add_pauli(
        &mut self,
        terms: Vec<(String, f64)>,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, p)| (l.as_str(), *p)).collect();
        let c = PauliChannel::new(&refs).map_err(value_error)?;
        self.add(c.into(), gates, qubits)
    }

    /// Amplitude damping (T1 decay) with probability `gamma` after every one-qubit gate,
    /// or after the `gates` / `qubits` a rule names.
    #[pyo3(signature = (gamma, gates = None, qubits = None))]
    fn add_amplitude_damping(
        &mut self,
        gamma: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::amplitude_damping(gamma).map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// Phase damping (pure dephasing) with parameter `lam` after every one-qubit gate, or
    /// after the `gates` / `qubits` a rule names.
    #[pyo3(signature = (lam, gates = None, qubits = None))]
    fn add_phase_damping(
        &mut self,
        lam: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::phase_damping(lam).map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// Thermal relaxation over `time` with times `t1`, `t2` (same unit, `t2 <= 2*t1`)
    /// towards an excited-state population `excited_state_population`, after every
    /// one-qubit gate or the `gates` / `qubits` a rule names, as Qiskit's
    /// `thermal_relaxation_error`.
    #[pyo3(signature = (t1, t2, time, excited_state_population = 0.0, gates = None, qubits = None))]
    fn add_thermal_relaxation(
        &mut self,
        t1: f64,
        t2: f64,
        time: f64,
        excited_state_population: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::thermal_relaxation_with_excited_population(
            t1,
            t2,
            time,
            excited_state_population,
        )
        .map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// A Kraus channel from its operators: 2×2 for a one-qubit error, 4×4 for a
    /// two-qubit one (index `x0 + 2*x1`, `x0` the gate's first qubit, as Qiskit's
    /// `kraus_error`). Without `gates` / `qubits`, a one-qubit channel follows every
    /// one-qubit gate and a two-qubit channel every two-qubit gate.
    #[pyo3(signature = (ops, gates = None, qubits = None))]
    fn add_kraus(
        &mut self,
        ops: Vec<Vec<Vec<Complex64>>>,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let error: QuantumError = match ops.first().map(Vec::len) {
            Some(2) => KrausChannel::new(
                ops.iter()
                    .map(|k| kraus_matrix::<2>(k))
                    .collect::<PyResult<_>>()?,
            )
            .map_err(value_error)?
            .into(),
            Some(4) => TwoQubitKrausChannel::new(
                ops.iter()
                    .map(|k| kraus_matrix::<4>(k))
                    .collect::<PyResult<_>>()?,
            )
            .map_err(value_error)?
            .into(),
            _ => {
                return Err(PyValueError::new_err(
                    "Kraus operators must all be 2x2 or all 4x4",
                ))
            }
        };
        self.add(error, gates, qubits)
    }

    /// Thermal relaxation after every `delay` on `qubits` (all qubits when `None`) over
    /// the delay's duration, with `t1`, `t2` in seconds (`t2 <= 2*t1`), as Aer's
    /// `RelaxationNoisePass` on `Delay` (what `NoiseModel.from_backend` installs). It
    /// acts after the errors added with `gates=["delay"]`; a later call replaces an
    /// earlier one on the qubits they share. Delays in `dt` need `set_dt`.
    #[pyo3(signature = (t1, t2, excited_state_population = 0.0, qubits = None))]
    fn add_delay_relaxation(
        &mut self,
        t1: f64,
        t2: f64,
        excited_state_population: f64,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner = self
            .inner
            .clone()
            .with_delay_relaxation(t1, t2, excited_state_population, qubits.as_deref())
            .map_err(value_error)?;
        Ok(())
    }

    /// The duration of one `dt` sample in seconds, for delays measured in `dt`.
    fn set_dt(&mut self, dt: f64) -> PyResult<()> {
        self.inner = self.inner.clone().with_dt(dt).map_err(value_error)?;
        Ok(())
    }

    /// Readout error: a true 0 is recorded as 1 with `p1_given_0`, a true 1 as 0 with
    /// `p0_given_1`. Without `qubits` on every qubit (replacing an earlier all-qubit
    /// error); with `qubits=[q]` on qubit `q` only, replacing the all-qubit error there,
    /// as Aer's `add_readout_error(e, [q])`. Correlated (multi-qubit) readout errors are
    /// not supported.
    #[pyo3(signature = (p1_given_0, p0_given_1, qubits = None))]
    fn add_readout(
        &mut self,
        p1_given_0: f64,
        p0_given_1: f64,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let error = ReadoutError::new(p1_given_0, p0_given_1).map_err(value_error)?;
        self.inner = match qubits.as_deref() {
            None => self.inner.clone().with_readout_error(error),
            Some(&[q]) => self.inner.clone().with_readout_error_on(q, error),
            Some(qs) => {
                return Err(PyValueError::new_err(format!(
                    "readout error qubits {qs:?}: give one qubit (correlated readout errors are not supported)"
                )))
            }
        };
        Ok(())
    }
}

/// One observable term from Python: a dense `(label, coeff)` pair or a sparse
/// `(letters, qubits, coeff)` triple.
#[derive(FromPyObject)]
enum PyTerm {
    Sparse(String, Vec<i64>, f64),
    Dense(String, f64),
}

/// The terms as dense `(label, coeff)` pairs on `num_qubits` qubits: dense labels pass
/// through unchanged (their checks come later), sparse terms are expanded with
/// `qcore_ir::sparse_label`.
fn dense_terms(num_qubits: usize, terms: Vec<PyTerm>) -> PyResult<Vec<(String, f64)>> {
    terms
        .into_iter()
        .map(|term| match term {
            PyTerm::Dense(label, coeff) => Ok((label, coeff)),
            PyTerm::Sparse(letters, qubits, coeff) => {
                let qubits = qubits
                    .into_iter()
                    .map(|q| {
                        usize::try_from(q).map_err(|_| {
                            PyValueError::new_err(format!(
                                "qubit {q} in a sparse Pauli term is negative"
                            ))
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                qcore_ir::sparse_label(num_qubits, &letters, &qubits)
                    .map(|label| (label, coeff))
                    .map_err(value_error)
            }
        })
        .collect()
}

fn observable(num_qubits: usize, terms: Vec<PyTerm>) -> PyResult<Observable> {
    let terms = dense_terms(num_qubits, terms)?;
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    Observable::from_labels(&refs).map_err(value_error)
}

/// Exact `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense `(label, coeff)` or
/// sparse `(letters, qubits, coeff)`.
#[pyfunction]
#[pyo3(signature = (circuit, terms, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn expectation(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<f64> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    simulate(circuit, s)?.expectation(&obs).map_err(value_error)
}

/// `⟨ψ|O|ψ⟩` on up to 10 000 qubits by Pauli propagation: the observable's Pauli strings
/// move back through the circuit, so the cost follows the number of strings, not the
/// number of qubits. `terms` are as in `expectation`, of any width; the circuit must be
/// bound and have no measurement, reset or control flow.
///
/// Every rotation that is not Clifford can double the strings, so small ones are dropped:
/// those with a coefficient below `min_coeff` (in the units of the observable) and the
/// smallest beyond `max_terms`. The value is then approximate, and the dict says how far
/// off it can be:
///
/// - `value`: the expectation value;
/// - `error_bound`: the exact value is within this distance, up to rounding. It is
///   guaranteed, 0 when nothing was dropped, and usually far above the real error;
/// - `bound_is_informative`: `False` when `error_bound` is no smaller than
///   `observable_norm`. Then the error is not known: lower `min_coeff`, raise `max_terms`,
///   or treat the value as a guess;
/// - `observable_norm`: `Σ |coeff|`, the largest value any state gives;
/// - `dropped_terms`, `peak_terms`: how often a string was dropped, and the most held;
/// - `rotations`: the non-Clifford rotations the circuit came down to.
///
/// It suits observables on few qubits and circuits that are shallow, close to Clifford or
/// weakly rotating. No random numbers are drawn and the result does not depend on the
/// thread count.
#[pyfunction]
#[pyo3(signature = (circuit, terms, min_coeff = 1e-6, max_terms = 1048576))]
fn pauli_propagation<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    min_coeff: f64,
    max_terms: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let terms = dense_terms(circuit.inner.num_qubits(), terms)?;
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    let options = qcore_rt::PauliPropagationOptions {
        min_coeff,
        max_terms,
    };
    let p = qcore_rt::pauli_propagation(&circuit.inner, &refs, options).map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("value", p.value)?;
    d.set_item("error_bound", p.error_bound)?;
    d.set_item("bound_is_informative", p.bound_is_informative())?;
    d.set_item("observable_norm", p.observable_norm)?;
    d.set_item("dropped_terms", p.dropped_terms)?;
    d.set_item("peak_terms", p.peak_terms)?;
    d.set_item("rotations", p.rotations)?;
    Ok(d)
}

fn estimate_options(allocation: &str, grouping: &str) -> PyResult<qcore_rt::EstimateOptions> {
    Ok(qcore_rt::EstimateOptions {
        allocation: match allocation {
            "equal" => qcore_rt::Allocation::Equal,
            "weighted" => qcore_rt::Allocation::Weighted,
            "variance" => qcore_rt::Allocation::Variance,
            "sampled" => qcore_rt::Allocation::Sampled,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown allocation {other:?}; expected \"equal\", \"weighted\", \"variance\" or \"sampled\""
                )))
            }
        },
        grouping: match grouping {
            "term_order" => qcore_rt::Grouping::TermOrder,
            "largest_first" => qcore_rt::Grouping::LargestFirst,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown grouping {other:?}; expected \"term_order\" or \"largest_first\""
                )))
            }
        },
    })
}

/// Shot-based estimate of `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense
/// `(label, coeff)` or sparse `(letters, qubits, coeff)`.
///
/// The terms are split into qubit-wise commuting groups (greedy, in term order, or by
/// decreasing `|coeff|` with `grouping="largest_first"`); each group runs the circuit
/// followed by a basis change (`h` for X, `sdg` then `h` for Y) and a measurement of
/// its qubits. With `allocation="equal"` (the default) every group runs `shots` shots.
/// With `"weighted"` or `"variance"`, `shots` is the total, at least 2 per group, split
/// in proportion to each group's `Σ |coeff|` or to its standard deviation from a pilot
/// round (a tenth of the shots, at least 2 per group). Returns a dict with `value`,
/// `std_error` (from the per-group sample variances), `groups`, `shots` (as given) and
/// `group_shots` (the shots each group ran). With `noise`, the basis-change gates get
/// gate errors and the measured bits readout errors. `method`, `max_bond` and
/// `truncation_threshold` are as in `run`. The circuit must have no measurement or
/// reset; `shots` must be at least 2.
#[pyfunction]
#[pyo3(signature = (circuit, terms, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, allocation = "equal", grouping = "term_order"))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn estimate<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    allocation: &str,
    grouping: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = estimate_options(allocation, grouping)?;
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
    let e = qcore_rt::estimate_with_options(
        backend.as_ref(),
        &circuit.inner,
        &obs,
        shots,
        seed,
        options,
    )
    .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("value", e.value)?;
    d.set_item("std_error", e.std_error)?;
    d.set_item("groups", e.groups)?;
    d.set_item("shots", e.shots)?;
    d.set_item("group_shots", e.group_shots)?;
    Ok(d)
}

/// Exact `⟨O⟩` and its gradient with respect to the circuit's parameters by adjoint
/// differentiation, returning `(value, gradient)`.
///
/// Parameter `i` takes `values[i]` (`len(values)` must equal `circuit.num_params`); a
/// parameter used nowhere gets 0. `terms` are dense `(label, coeff)` or sparse
/// `(letters, qubits, coeff)`, as in `expectation`. The circuit must have no
/// measurement, reset or control flow.
#[pyfunction]
fn gradient(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
) -> PyResult<(f64, Vec<f64>)> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let g = qcore_rt::gradient(&circuit.inner, &obs, &values).map_err(value_error)?;
    Ok((g.value, g.gradient))
}

/// Shot-based gradient of `⟨O⟩` by the parameter-shift rule, returning
/// `(gradient, std_errors)`.
///
/// Each occurrence `θ_j = coeff_j · values[i]` of a parameter in `circuit` is shifted by
/// `±π/2` and estimated with `shots` shots, adding `coeff_j · (E₊ − E₋) / 2` to
/// component `i`. The seeds of the runs come from one seeded stream (from `seed`) in
/// occurrence order (`+` before `−`), so the same seed and options give the same
/// gradient. Cost: `2 × occurrences` estimates, each measuring every qubit-wise
/// commuting group of the observable. `terms`, `noise`, `method`, `max_bond`,
/// `truncation_threshold`, `allocation` and `grouping` are as in `estimate`; the circuit
/// must have no measurement, reset or control flow.
#[pyfunction]
#[pyo3(signature = (circuit, terms, values, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, allocation = "equal", grouping = "term_order"))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn parameter_shift(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    allocation: &str,
    grouping: &str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let options = estimate_options(allocation, grouping)?;
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
    let g = qcore_rt::parameter_shift(
        backend.as_ref(),
        &circuit.inner,
        &obs,
        &values,
        shots,
        seed,
        options,
    )
    .map_err(value_error)?;
    Ok((g.gradient, g.std_errors))
}

/// Two real `(P, P)` arrays: a shot-based Hessian and its standard errors.
type RealPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

/// A row-major `n × n` real matrix as a 2-D NumPy array.
fn real_square<'py>(py: Python<'py>, m: Vec<f64>, n: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    m.into_pyarray(py).reshape([n, n])
}

/// Exact `⟨O⟩`, its gradient and its Hessian with respect to the circuit's parameters,
/// returning `(value, gradient, hessian)` with `hessian` a `(P, P)` `float64` array.
///
/// Per occurrence of a parameter, two adjoint passes with only that angle shifted by
/// `±π/2` give one row of the Hessian exactly (the parameter-shift rule on the adjoint
/// gradient); cost `1 + 2 × occurrences` adjoint passes. The result is symmetric and the
/// same for every thread count. `value` and `gradient` equal `gradient(...)`'s. `terms`
/// and `values` are as in `gradient`; the circuit must have no measurement, reset or
/// control flow.
#[pyfunction]
fn hessian<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
) -> PyResult<(f64, Vec<f64>, Bound<'py, PyArray2<f64>>)> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let h = qcore_rt::hessian(&circuit.inner, &obs, &values).map_err(value_error)?;
    let n = h.gradient.len();
    Ok((h.value, h.gradient, real_square(py, h.hessian, n)?))
}

/// Shot-based Hessian of `⟨O⟩` by the second-order parameter-shift rule, returning
/// `(hessian, std_errors)`, both `(P, P)` `float64` arrays.
///
/// Per pair of occurrences `j < k` the circuit runs with both angles shifted by `±π/2`
/// (`(E₊₊ − E₊₋ − E₋₊ + E₋₋)/4`), per occurrence with its angle shifted by `π` and
/// unshifted (`(E(θ+π) − E(θ))/2`), each run an `estimate` with `shots` shots. The seeds
/// come from one seeded stream (from `seed`), pairs in occurrence order, so the same seed
/// and options give the same Hessian. Cost: `2 × occurrences²` estimates. The other
/// arguments are as in `parameter_shift`.
#[pyfunction]
#[pyo3(signature = (circuit, terms, values, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, allocation = "equal", grouping = "term_order"))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn parameter_shift_hessian<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    allocation: &str,
    grouping: &str,
) -> PyResult<RealPair<'py>> {
    let options = estimate_options(allocation, grouping)?;
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
    let n = circuit.inner.num_params();
    let h = qcore_rt::parameter_shift_hessian(
        backend.as_ref(),
        &circuit.inner,
        &obs,
        &values,
        shots,
        seed,
        options,
    )
    .map_err(value_error)?;
    Ok((
        real_square(py, h.hessian, n)?,
        real_square(py, h.std_errors, n)?,
    ))
}

/// The Fubini–Study metric tensor `g` of the circuit's final state at `values`, a
/// `(P, P)` `float64` array (the quantum Fisher information is `4 g`).
///
/// `g[a, b] = Re(⟨∂_a ψ|∂_b ψ⟩ − ⟨∂_a ψ|ψ⟩⟨ψ|∂_b ψ⟩)`, exact on the state vector, symmetric
/// and positive semidefinite; cost about one forward pass per parameter occurrence. The
/// circuit must have no measurement, reset or control flow.
///
/// `approx` picks the part: `"full"` (every entry), `"block"` (the pairs of gates within
/// one layer of generators read in one product basis) or `"diag"` (each gate with itself
/// only). A part drops pairs of gates, not of parameters, then applies the chain rule: it
/// is positive semidefinite, and equals the full metric's entries when no parameter is
/// used twice. Without `shots` it is exact. With `shots` per circuit it is estimated on
/// the state-vector simulator with `seed`: the full metric by the parameter-shift rule on
/// the fidelity (it can be indefinite), the parts from sample covariances. `shots` below
/// 2 is a `ValueError`.
#[pyfunction]
#[pyo3(signature = (circuit, values, approx = "full", shots = None, seed = 0))]
fn metric_tensor<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    values: Vec<f64>,
    approx: &str,
    shots: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let approx = metric_approx(approx)?;
    let g = match shots {
        None => {
            qcore_rt::metric_tensor_approx(&circuit.inner, &values, approx).map_err(value_error)?
        }
        Some(shots) => {
            qcore_rt::metric_tensor_shots(
                &StateVectorBackend::default(),
                &circuit.inner,
                &values,
                approx,
                shots,
                seed,
            )
            .map_err(value_error)?
            .metric
        }
    };
    real_square(py, g, circuit.inner.num_params())
}

/// `"full"`, `"block"` or `"diag"` as a [`MetricApprox`].
fn metric_approx(name: &str) -> PyResult<MetricApprox> {
    match name {
        "full" => Ok(MetricApprox::Full),
        "block" => Ok(MetricApprox::BlockDiagonal),
        "diag" => Ok(MetricApprox::Diagonal),
        other => Err(PyValueError::new_err(format!(
            "unknown metric approximation {other:?}: use \"full\", \"block\" or \"diag\""
        ))),
    }
}

/// The name [`metric_approx`] reads back.
fn metric_approx_name(approx: MetricApprox) -> &'static str {
    match approx {
        MetricApprox::BlockDiagonal => "block",
        MetricApprox::Diagonal => "diag",
        _ => "full",
    }
}

/// The natural-gradient direction of `⟨O⟩`, returning `(value, gradient, direction)`.
///
/// `direction` solves `(g + regularization · I) x = gradient`, where `g` is
/// `metric_tensor(circuit, values)`, by a Cholesky factorisation. `regularization` must
/// be finite and at least 0; a matrix that is not positive definite (for example
/// `regularization = 0` with a redundant parameter) raises `ValueError`. It is a step
/// direction, not an optimizer.
#[pyfunction]
fn natural_gradient(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
    regularization: f64,
) -> PyResult<(f64, Vec<f64>, Vec<f64>)> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let r = qcore_rt::natural_gradient(&circuit.inner, &obs, &values, regularization)
        .map_err(value_error)?;
    Ok((r.value, r.gradient, r.direction))
}

/// The exact `⟨O⟩`, its gradient and the metric tensor in one call, returning
/// `(value, gradient, metric)` with `metric` a `(P, P)` `float64` array: what
/// `minimize(..., method="qng")` wants from `fun`.
///
/// `value` and `gradient` equal `gradient(...)`'s and `metric` equals
/// `metric_tensor(circuit, values)`. `terms` and `values` are as in `gradient`; the
/// circuit must have no measurement, reset or control flow.
#[pyfunction]
fn metric_evaluation<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
) -> PyResult<(f64, Vec<f64>, Bound<'py, PyArray2<f64>>)> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let e = qcore_rt::metric_evaluation(&circuit.inner, &obs, &values).map_err(value_error)?;
    let gradient = e.gradient.unwrap_or_default();
    let metric = e.metric.unwrap_or_default();
    let n = gradient.len();
    Ok((e.value, gradient, real_square(py, metric, n)?))
}

/// A square matrix-like (a NumPy array or nested sequences of numbers) as its entries
/// in row-major order, or `None` when it is not a two-dimensional square array.
fn square_matrix(m: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    let array = m
        .py()
        .import("numpy")
        .ok()?
        .call_method1("asarray", (m, "float64"))
        .ok()?;
    let array = array.cast_into::<PyArray2<f64>>().ok()?;
    let view = array.readonly();
    let view = view.as_array();
    let (rows, columns) = view.dim();
    (rows == columns).then(|| view.iter().copied().collect())
}

/// What one call of a cost asks for, as `minimize(..., pass_request=True)` passes it
/// to `fun(x, request)`: `gradient`, `metric` and `hessian` (bools; the value is always
/// wanted), `value_shots` (shots for the value estimate) and `gradient_shots` (shots per
/// gradient component), `None` for the cost's own default. With `metric=True`,
/// `metric_approx` (`"full"`, `"block"` or `"diag"`) is the part of the metric wanted and
/// `metric_shots` the shots per metric circuit.
///
/// A cost may return more than it was asked for; the optimizers then use what came
/// back. `Request()` asks for the value alone; the constructor takes the same names as
/// keywords, for calling a cost such as `shot_cost`'s directly.
#[pyclass(name = "Request", module = "qcore", frozen)]
#[derive(Clone)]
struct PyRequest {
    inner: Request,
}

#[pymethods]
impl PyRequest {
    #[new]
    #[pyo3(signature = (gradient = false, metric = false, hessian = false, value_shots = None, gradient_shots = None, metric_approx = "full", metric_shots = None))]
    fn new(
        gradient: bool,
        metric: bool,
        hessian: bool,
        value_shots: Option<u64>,
        gradient_shots: Option<Vec<u64>>,
        metric_approx: &str,
        metric_shots: Option<u64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Request::value()
                .gradient(gradient)
                .metric(metric)
                .hessian(hessian)
                .with_value_shots(value_shots)
                .with_gradient_shots(gradient_shots)
                .with_metric_approx(self::metric_approx(metric_approx)?)
                .with_metric_shots(metric_shots),
        })
    }

    /// The part of the metric wanted: `"full"`, `"block"` or `"diag"`.
    #[getter]
    fn metric_approx(&self) -> &'static str {
        metric_approx_name(self.inner.metric_approx)
    }

    /// Shots per metric circuit, or `None` for the cost's default.
    #[getter]
    fn metric_shots(&self) -> Option<u64> {
        self.inner.metric_shots
    }

    /// Whether the gradient is wanted.
    #[getter]
    fn gradient(&self) -> bool {
        self.inner.gradient
    }

    /// Whether the metric tensor is wanted.
    #[getter]
    fn metric(&self) -> bool {
        self.inner.metric
    }

    /// Whether the Hessian is wanted.
    #[getter]
    fn hessian(&self) -> bool {
        self.inner.hessian
    }

    /// Shots for the value estimate, or `None` for the cost's default.
    #[getter]
    fn value_shots(&self) -> Option<u64> {
        self.inner.value_shots
    }

    /// Shots per gradient component, or `None` for the cost's default.
    #[getter]
    fn gradient_shots(&self) -> Option<Vec<u64>> {
        self.inner.gradient_shots.clone()
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!(
            "Request(gradient={}, metric={}, hessian={}, value_shots={}, gradient_shots={}, metric_approx={:?}, metric_shots={})",
            py_bool(r.gradient),
            py_bool(r.metric),
            py_bool(r.hessian),
            r.value_shots.map_or("None".to_string(), |v| v.to_string()),
            r.gradient_shots
                .as_ref()
                .map_or("None".to_string(), |v| format!("{v:?}")),
            metric_approx_name(r.metric_approx),
            r.metric_shots.map_or("None".to_string(), |v| v.to_string()),
        )
    }
}

fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// What one call of a cost returns: `value`, and when computed `gradient`, `metric` and
/// `hessian` (`(P, P)` arrays), `shots` (the shots the call ran) and the standard errors
/// `value_std_error` and `gradient_std_errors`.
///
/// `fun` may return one in place of a tuple for every `minimize` method. `"icans"` reads
/// `gradient_std_errors`; `OptimizeResult.shots` sums `shots` when every call reports
/// them. A `metric` or `hessian` that is not a square matrix is a `ValueError`.
#[pyclass(name = "Evaluation", module = "qcore", frozen)]
#[derive(Clone)]
struct PyEvaluation {
    inner: Evaluation,
}

/// The side of a square matrix stored row-major in `m`.
fn side(m: &[f64]) -> usize {
    (m.len() as f64).sqrt().round() as usize
}

#[pymethods]
impl PyEvaluation {
    #[new]
    #[pyo3(signature = (value, gradient = None, metric = None, hessian = None, shots = None, value_std_error = None, gradient_std_errors = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        value: f64,
        gradient: Option<Vec<f64>>,
        metric: Option<&Bound<'_, PyAny>>,
        hessian: Option<&Bound<'_, PyAny>>,
        shots: Option<u64>,
        value_std_error: Option<f64>,
        gradient_std_errors: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let square = |name: &str, m: Option<&Bound<'_, PyAny>>| -> PyResult<Option<Vec<f64>>> {
            m.map(|m| {
                square_matrix(m).ok_or_else(|| {
                    PyValueError::new_err(format!("{name} must be a square matrix of numbers"))
                })
            })
            .transpose()
        };
        let mut inner = Evaluation::value_only(value);
        inner.gradient = gradient;
        inner.metric = square("metric", metric)?;
        inner.hessian = square("hessian", hessian)?;
        inner.shots = shots;
        inner.value_std_error = value_std_error;
        inner.gradient_std_errors = gradient_std_errors;
        Ok(Self { inner })
    }

    /// The cost's value.
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    /// The gradient, or `None`.
    #[getter]
    fn gradient(&self) -> Option<Vec<f64>> {
        self.inner.gradient.clone()
    }

    /// The metric tensor as a `(P, P)` `float64` array, or `None`.
    #[getter]
    fn metric<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.inner
            .metric
            .clone()
            .map(|m| {
                let n = side(&m);
                real_square(py, m, n)
            })
            .transpose()
    }

    /// The Hessian as a `(P, P)` `float64` array, or `None`.
    #[getter]
    fn hessian<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.inner
            .hessian
            .clone()
            .map(|m| {
                let n = side(&m);
                real_square(py, m, n)
            })
            .transpose()
    }

    /// The shots the call ran, or `None`.
    #[getter]
    fn shots(&self) -> Option<u64> {
        self.inner.shots
    }

    /// The value's standard error, or `None`.
    #[getter]
    fn value_std_error(&self) -> Option<f64> {
        self.inner.value_std_error
    }

    /// Each gradient component's standard error, or `None`.
    #[getter]
    fn gradient_std_errors(&self) -> Option<Vec<f64>> {
        self.inner.gradient_std_errors.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Evaluation(value={}, gradient={}, shots={})",
            self.inner.value,
            self.inner
                .gradient
                .as_ref()
                .map_or("None".to_string(), |g| format!("{g:?}")),
            self.inner
                .shots
                .map_or("None".to_string(), |s| s.to_string()),
        )
    }
}

/// The exact cost of `exact_cost`: called as `cost(x, request)`, it returns an
/// `Evaluation` with the value and only the requested gradient, metric and Hessian.
#[pyclass(name = "ExactCost", module = "qcore", frozen)]
struct PyExactCost {
    circuit: Circuit,
    observable: Observable,
}

#[pymethods]
impl PyExactCost {
    fn __call__(&self, x: Vec<f64>, request: &PyRequest) -> PyResult<PyEvaluation> {
        let inner = qcore_rt::exact_cost(&self.circuit, &self.observable)(&x, &request.inner)
            .map_err(value_error)?;
        Ok(PyEvaluation { inner })
    }
}

/// A cost for `minimize(..., pass_request=True)` that computes `⟨O⟩` exactly and only
/// the parts each request asks for: the value by `expectation`, the gradient by adjoint
/// differentiation, the metric by `metric_tensor`, the Hessian by `hessian`.
///
/// Returns a callable `cost(x, request)` giving an `Evaluation` (no shots or standard
/// errors: it is exact). `terms` are as in `expectation`; the circuit must have no
/// measurement, reset or control flow.
#[pyfunction]
fn exact_cost(circuit: &PyCircuit, terms: Vec<PyTerm>) -> PyResult<PyExactCost> {
    let observable = observable(circuit.inner.num_qubits(), terms)?;
    Ok(PyExactCost {
        circuit: circuit.inner.clone(),
        observable,
    })
}

/// The shot-based cost of `shot_cost`: called as `cost(x, request)`, it returns an
/// `Evaluation` with the estimated value, the requested gradient, the shots spent and
/// the standard errors. Each call advances its own seed stream.
#[pyclass(name = "ShotCost", module = "qcore")]
struct PyShotCost {
    inner: qcore_rt::ShotCost<StateVectorBackend>,
}

#[pymethods]
impl PyShotCost {
    fn __call__(&mut self, x: Vec<f64>, request: &PyRequest) -> PyResult<PyEvaluation> {
        let inner = self
            .inner
            .evaluate(&x, &request.inner)
            .map_err(value_error)?;
        Ok(PyEvaluation { inner })
    }
}

/// A cost for `minimize(..., pass_request=True)` that estimates `⟨O⟩` from shots on the
/// state-vector simulator, and the gradient, when requested, by the parameter-shift rule
/// with shots per component.
///
/// Returns a callable `cost(x, request)` giving an `Evaluation`. The value takes the
/// request's `value_shots` (or `default_shots`); gradient component `i` takes
/// `gradient_shots[i]` (or `default_shots`) per shifted estimate. Each `Evaluation`
/// reports the shots its estimates ran and the standard errors of the value and of each
/// gradient component. `allocation` is as in `estimate`; with `"sampled"` (one term
/// drawn per shot by `|c_k| / Σ|c_k|`) and `method="icans"` this is Rosalin.
///
/// Every call draws two seeds from one stream started at `seed`, the value's then the
/// gradient's, so call `n` gets the same seeds whatever earlier calls asked for. A
/// Hessian request, or `gradient_shots` of the wrong length, is a `ValueError`.
#[pyfunction]
#[pyo3(signature = (circuit, terms, default_shots, seed = 0, allocation = "equal"))]
fn shot_cost(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    default_shots: usize,
    seed: u64,
    allocation: &str,
) -> PyResult<PyShotCost> {
    let observable = observable(circuit.inner.num_qubits(), terms)?;
    let options = estimate_options(allocation, "term_order")?;
    Ok(PyShotCost {
        inner: qcore_rt::ShotCost::new(
            StateVectorBackend::default(),
            circuit.inner.clone(),
            observable,
            default_shots,
            options,
            seed,
        ),
    })
}

/// `|⟨ψ(x)|ψ(y)⟩|²` for the circuit's final states at parameters `x` and `y`.
///
/// Without `shots` it is exact, from two state vectors. With `shots` it is estimated by
/// running `U(y)† U(x)` and counting the all-zero outcomes (the compute–uncompute
/// method), with `seed`; the estimate's standard error is `√(F(1 − F) / shots)`. The
/// circuit must have no measurement, reset or control flow (`ValueError`); `shots`
/// below 2 is a `ValueError`. `fidelity=lambda x, y: qcore.fidelity(circuit, x, y)` is
/// what `minimize(..., method="qnspsa")` takes.
#[pyfunction]
#[pyo3(signature = (circuit, x, y, shots = None, seed = 0))]
fn fidelity(
    circuit: &PyCircuit,
    x: Vec<f64>,
    y: Vec<f64>,
    shots: Option<usize>,
    seed: u64,
) -> PyResult<f64> {
    match shots {
        None => qcore_rt::fidelity(&circuit.inner, &x, &y).map_err(value_error),
        Some(shots) => qcore_rt::fidelity_shots(
            &StateVectorBackend::default(),
            &circuit.inner,
            &x,
            &y,
            shots,
            seed,
        )
        .map(|e| e.value)
        .map_err(value_error),
    }
}

/// The outcome of `minimize`: `x` (a NumPy array), `value`, `iterations`,
/// `evaluations`, `converged`, `reason`, `history`, `shots`, `history_shots` and
/// `max_violation`.
#[pyclass(name = "OptimizeResult", module = "qcore", frozen)]
struct PyOptimizeResult {
    x: Vec<f64>,
    /// The cost at `x`.
    #[pyo3(get)]
    value: f64,
    /// Steps taken; for CMA-ES, generations.
    #[pyo3(get)]
    iterations: usize,
    /// Calls of the cost function.
    #[pyo3(get)]
    evaluations: usize,
    /// `True` when the run stopped on a tolerance (never for SPSA). A converged COBYLA
    /// result violates no constraint by more than `feasibility_tolerance`.
    #[pyo3(get)]
    converged: bool,
    /// `"gradient_tolerance"`, `"value_tolerance"`, `"max_iterations"`, for
    /// Nelder–Mead, L-BFGS-B, COBYLA and CMA-ES `"max_evaluations"`, for Nelder–Mead
    /// `"simplex_tolerance"`, for Newton-CG and CMA-ES `"step_tolerance"`, for iCANS and
    /// QNG `"shot_budget"`, for COBYLA `"radius_tolerance"` (the trust region reached
    /// `final_radius`) or `"infeasible"` (it did, but no evaluated point is within
    /// `feasibility_tolerance`), for COBYLA and CMA-ES `"rounding_errors"`, or for CMA-ES
    /// `"diverged"` (the steps grew to `1e4` times `initial_step`).
    #[pyo3(get)]
    reason: &'static str,
    history: Vec<(usize, f64, Option<f64>)>,
    /// The shots every call of `fun` reported in its `Evaluation`, summed; `None` when
    /// one call reported none (every tuple-returning `fun`).
    #[pyo3(get)]
    shots: Option<u64>,
    history_shots: Vec<Option<u64>>,
    /// The greatest violation of a constraint or bound at `x` (0 when all hold) for
    /// `method="cobyla"`, `None` for every other method.
    #[pyo3(get)]
    max_violation: Option<f64>,
}

#[pymethods]
impl PyOptimizeResult {
    /// The final parameters, as a one-dimensional `float64` array.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.x)
    }

    /// One `(iteration, value, gradient_norm)` per iteration, the start included;
    /// `gradient_norm` is the max-norm of the gradient, `None` for SPSA, Nelder–Mead,
    /// COBYLA and CMA-ES. For CMA-ES `value` is the best cost of each generation.
    #[getter]
    fn history(&self) -> Vec<(usize, f64, Option<f64>)> {
        self.history.clone()
    }

    /// The running shot total at each `history` entry, as `shots` counts it.
    #[getter]
    fn history_shots(&self) -> Vec<Option<u64>> {
        self.history_shots.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizeResult(value={}, iterations={}, evaluations={}, converged={}, reason={:?})",
            self.value, self.iterations, self.evaluations, self.converged, self.reason
        )
    }
}

fn option_number(key: &str, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    v.extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("option `{key}` must be a number")))
}

fn option_count(key: &str, v: &Bound<'_, PyAny>) -> PyResult<usize> {
    v.extract::<usize>().map_err(|_| {
        PyValueError::new_err(format!("option `{key}` must be a non-negative integer"))
    })
}

fn option_seed(key: &str, v: &Bound<'_, PyAny>) -> PyResult<u64> {
    v.extract::<u64>().map_err(|_| {
        PyValueError::new_err(format!("option `{key}` must be a non-negative integer"))
    })
}

/// A shot count, or `None` to leave it to the cost.
fn option_shots(key: &str, v: &Bound<'_, PyAny>) -> PyResult<Option<u64>> {
    if v.is_none() {
        Ok(None)
    } else {
        option_seed(key, v).map(Some)
    }
}

fn option_bool(key: &str, v: &Bound<'_, PyAny>) -> PyResult<bool> {
    v.extract::<bool>()
        .map_err(|_| PyValueError::new_err(format!("option `{key}` must be a bool")))
}

/// `bounds=[(lower, upper), ...]`, `None` for an open side, as in SciPy.
fn option_bounds(v: &Bound<'_, PyAny>) -> PyResult<Bounds> {
    let pairs: Vec<(Option<f64>, Option<f64>)> = v.extract().map_err(|_| {
        PyValueError::new_err(
            "option `bounds` must be a sequence of (lower, upper) pairs of numbers or None",
        )
    })?;
    Bounds::new(&pairs).map_err(|e| PyValueError::new_err(format!("option `bounds`: {e}")))
}

/// The first exception a constraint function raised. `Constraints` functions return plain
/// values, so the exception waits here until the run has stopped.
type ConstraintError = Arc<Mutex<Option<PyErr>>>;

/// What the constraint function `fun` returns at `x`: a sequence of floats or a float.
fn constraint_values(fun: &Bound<'_, PyAny>, x: &[f64]) -> PyResult<Vec<f64>> {
    let out = fun.call1((PyList::new(fun.py(), x)?,))?;
    // The sequence first: NumPy deprecates reading a one-element array as a float.
    out.extract::<Vec<f64>>()
        .or_else(|_| out.extract::<f64>().map(|v| vec![v]))
        .map_err(|_| {
            PyValueError::new_err("a constraint's fun must return a float or a sequence of floats")
        })
}

/// `constraints=[{"type": "ineq" | "eq", "fun": f}, ...]`, SciPy's dictionaries, and where
/// an exception raised in one of the functions is kept.
fn option_constraints(v: &Bound<'_, PyAny>) -> PyResult<(Constraints, ConstraintError)> {
    let expected = || {
        PyValueError::new_err(
            "option `constraints` must be a list of {\"type\": \"ineq\" or \"eq\", \"fun\": callable} dictionaries",
        )
    };
    let error = ConstraintError::default();
    let mut constraints = Constraints::new();
    let items: Vec<Bound<'_, PyDict>> = v.extract().map_err(|_| expected())?;
    for item in items {
        let (mut kind, mut fun) = (None, None);
        for (key, value) in item.iter() {
            match key.extract::<String>().map_err(|_| expected())?.as_str() {
                "type" => kind = Some(value.extract::<String>().map_err(|_| expected())?),
                "fun" => fun = Some(value),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "option `constraints`: unknown key \"{other}\"; \
                         expected \"type\" and \"fun\""
                    )))
                }
            }
        }
        let (Some(kind), Some(fun)) = (kind, fun) else {
            return Err(expected());
        };
        if !fun.is_callable() {
            return Err(expected());
        }
        let fun = fun.unbind();
        let kept = error.clone();
        let values = move |x: &[f64]| {
            Python::attach(|py| constraint_values(fun.bind(py), x)).unwrap_or_else(|e| {
                *kept.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
                // Not finite, so the run stops here; `minimize` raises the exception.
                vec![f64::NAN]
            })
        };
        constraints = match kind.as_str() {
            "ineq" => constraints.at_least_zero(values),
            "eq" => constraints.equal_zero(values),
            other => {
                return Err(PyValueError::new_err(format!(
                    "option `constraints`: unknown type \"{other}\"; expected \"ineq\" (fun(x) >= 0) or \"eq\" (fun(x) = 0)"
                )))
            }
        };
    }
    Ok((constraints, error))
}

enum AnyOptimizer {
    GradientDescent(GradientDescent),
    Adam(Adam),
    Lbfgs(Lbfgs),
    Spsa(Spsa),
    NelderMead(NelderMead),
    Qng(Qng),
    Newton(Newton),
    NewtonCg(NewtonCg),
    TrustNcg(TrustNcg),
    LbfgsB(LbfgsB),
    Icans(Icans),
    /// QN-SPSA with the `fidelity` callable.
    QnSpsa(QnSpsa, Py<PyAny>),
    /// COBYLA with the exception a constraint function may leave.
    Cobyla(Cobyla, ConstraintError),
    CmaEs(CmaEs),
}

/// The refusal of `bounds` by a method that takes none.
fn no_bounds(method: &str) -> PyErr {
    PyValueError::new_err(format!(
        "method \"{method}\" does not take `bounds`; use \"gradient_descent\", \"adam\", \"spsa\", \"nelder_mead\", \"lbfgs_b\", \"cobyla\" or \"cma_es\""
    ))
}

/// A count, or `None` for a default that the optimizer works out (`max_cg_iterations`:
/// `20·P`; CMA-ES's `population` and `max_evaluations`).
fn option_optional_count(key: &str, v: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if v.is_none() {
        Ok(None)
    } else {
        option_count(key, v).map(Some)
    }
}

fn optimizer_for(method: &str, options: Option<&Bound<'_, PyDict>>) -> PyResult<AnyOptimizer> {
    let unknown = |key: &str, names: &str| {
        if key == "constraints" {
            return PyValueError::new_err(format!(
                "method \"{method}\" does not take `constraints`; use \"cobyla\""
            ));
        }
        PyValueError::new_err(format!(
            "unknown option `{key}` for method \"{method}\"; expected one of {names}"
        ))
    };
    let items: Vec<(String, Bound<'_, PyAny>)> = match options {
        Some(d) => d
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v)))
            .collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    match method {
        "gradient_descent" => {
            let mut o = GradientDescent::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "momentum" => o.momentum = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, momentum, max_iterations, gradient_tolerance, value_tolerance, bounds",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::GradientDescent(o))
        }
        "adam" => {
            let mut o = Adam::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "beta1" => o.beta1 = option_number(k, v)?,
                    "beta2" => o.beta2 = option_number(k, v)?,
                    "epsilon" => o.epsilon = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, beta1, beta2, epsilon, max_iterations, gradient_tolerance, value_tolerance, bounds",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Adam(o))
        }
        "lbfgs" => {
            let mut o = Lbfgs::default();
            for (k, v) in &items {
                match k.as_str() {
                    "memory" => o.memory = option_count(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "max_line_search_steps" => o.max_line_search_steps = option_count(k, v)?,
                    "line_search" => {
                        o.line_search = match v.extract::<String>().ok().as_deref() {
                            Some("armijo") => LineSearch::Armijo,
                            Some("strong_wolfe") => LineSearch::StrongWolfe,
                            _ => {
                                return Err(PyValueError::new_err(
                                    "option `line_search` must be \"armijo\" or \"strong_wolfe\"",
                                ))
                            }
                        }
                    }
                    "bounds" => return Err(no_bounds(method)),
                    _ => {
                        return Err(unknown(
                            k,
                            "memory, max_iterations, gradient_tolerance, value_tolerance, max_line_search_steps, line_search",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Lbfgs(o))
        }
        "spsa" => {
            let mut o = Spsa::default();
            let mut calibration = SpsaCalibration {
                steps: 0,
                ..SpsaCalibration::default()
            };
            let mut calibration_option = None;
            for (k, v) in &items {
                match k.as_str() {
                    "a" => o.a = option_number(k, v)?,
                    "c" => o.c = option_number(k, v)?,
                    "big_a" => o.big_a = option_number(k, v)?,
                    "alpha" => o.alpha = option_number(k, v)?,
                    "gamma" => o.gamma = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "seed" => o.seed = option_seed(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    "resamplings" => o.resamplings = option_count(k, v)?,
                    "calibration_steps" => calibration.steps = option_count(k, v)?,
                    "target_magnitude" => {
                        calibration.target_magnitude = option_number(k, v)?;
                        calibration_option = Some(k.as_str());
                    }
                    "calibration_seed" => {
                        calibration.seed = option_seed(k, v)?;
                        calibration_option = Some(k.as_str());
                    }
                    _ => {
                        return Err(unknown(
                            k,
                            "a, c, big_a, alpha, gamma, max_iterations, seed, bounds, resamplings, calibration_steps, target_magnitude, calibration_seed",
                        ))
                    }
                }
            }
            if calibration.steps > 0 {
                o.calibration = Some(calibration);
            } else if let Some(k) = calibration_option {
                return Err(PyValueError::new_err(format!(
                    "option `{k}` needs `calibration_steps` > 0"
                )));
            }
            Ok(AnyOptimizer::Spsa(o))
        }
        "nelder_mead" => {
            let mut o = NelderMead::default();
            for (k, v) in &items {
                match k.as_str() {
                    "adaptive" => o.adaptive = option_bool(k, v)?,
                    "xatol" => o.xatol = option_number(k, v)?,
                    "fatol" => o.fatol = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = Some(option_count(k, v)?),
                    "max_evaluations" => o.max_evaluations = Some(option_count(k, v)?),
                    "initial_simplex" => {
                        o.initial_simplex = Some(v.extract::<Vec<Vec<f64>>>().map_err(|_| {
                            PyValueError::new_err(
                                "option `initial_simplex` must be a sequence of n + 1 vertices of n numbers",
                            )
                        })?)
                    }
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    _ => {
                        return Err(unknown(
                            k,
                            "adaptive, xatol, fatol, max_iterations, max_evaluations, initial_simplex, bounds",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::NelderMead(o))
        }
        "qng" => {
            let mut o = Qng::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "regularization" => o.regularization = option_number(k, v)?,
                    "backtracking" => o.backtracking = option_bool(k, v)?,
                    "max_line_search_steps" => o.max_line_search_steps = option_count(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "metric" => {
                        let name = v.extract::<String>().map_err(|_| {
                            PyValueError::new_err(
                                "option `metric` must be \"full\", \"block\" or \"diag\"",
                            )
                        })?;
                        o.metric = metric_approx(&name)?;
                    }
                    "absolute_metric" => o.absolute_metric = option_bool(k, v)?,
                    "value_shots" => o.value_shots = option_shots(k, v)?,
                    "gradient_shots" => o.gradient_shots = option_shots(k, v)?,
                    "metric_shots" => o.metric_shots = option_shots(k, v)?,
                    "shot_budget" => o.shot_budget = option_shots(k, v)?,
                    "bounds" => return Err(no_bounds(method)),
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, regularization, backtracking, max_line_search_steps, max_iterations, gradient_tolerance, value_tolerance, metric, absolute_metric, value_shots, gradient_shots, metric_shots, shot_budget",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Qng(o))
        }
        "newton" => {
            let mut o = Newton::default();
            for (k, v) in &items {
                match k.as_str() {
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "max_line_search_steps" => o.max_line_search_steps = option_count(k, v)?,
                    "bounds" => return Err(no_bounds(method)),
                    _ => {
                        return Err(unknown(
                            k,
                            "max_iterations, gradient_tolerance, value_tolerance, max_line_search_steps",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Newton(o))
        }
        "newton_cg" => {
            let mut o = NewtonCg::default();
            for (k, v) in &items {
                match k.as_str() {
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "step_tolerance" => o.step_tolerance = option_number(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "max_cg_iterations" => o.max_cg_iterations = option_optional_count(k, v)?,
                    "armijo" => o.armijo = option_number(k, v)?,
                    "curvature" => o.curvature = option_number(k, v)?,
                    "bounds" => return Err(no_bounds(method)),
                    _ => {
                        return Err(unknown(
                            k,
                            "max_iterations, step_tolerance, gradient_tolerance, value_tolerance, max_cg_iterations, armijo, curvature",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::NewtonCg(o))
        }
        "trust_ncg" => {
            let mut o = TrustNcg::default();
            for (k, v) in &items {
                match k.as_str() {
                    "initial_radius" => o.initial_radius = option_number(k, v)?,
                    "max_radius" => o.max_radius = option_number(k, v)?,
                    "eta" => o.eta = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "bounds" => return Err(no_bounds(method)),
                    _ => {
                        return Err(unknown(
                            k,
                            "initial_radius, max_radius, eta, max_iterations, gradient_tolerance, value_tolerance",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::TrustNcg(o))
        }
        "lbfgs_b" => {
            let mut o = LbfgsB::default();
            for (k, v) in &items {
                match k.as_str() {
                    "memory" => o.memory = option_count(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "max_evaluations" => o.max_evaluations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "max_line_search_steps" => o.max_line_search_steps = option_count(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    _ => {
                        return Err(unknown(
                            k,
                            "memory, max_iterations, max_evaluations, gradient_tolerance, value_tolerance, max_line_search_steps, bounds",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::LbfgsB(o))
        }
        "icans" => {
            let mut o = Icans::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "lipschitz" => o.lipschitz = Some(option_number(k, v)?),
                    "min_shots" => o.min_shots = option_seed(k, v)?,
                    "mu" => o.mu = option_number(k, v)?,
                    "bias" => o.bias = option_number(k, v)?,
                    "value_shots" => o.value_shots = option_seed(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "shot_budget" => {
                        o.shot_budget = if v.is_none() {
                            None
                        } else {
                            Some(option_seed(k, v)?)
                        }
                    }
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, lipschitz, min_shots, mu, bias, value_shots, max_iterations, shot_budget",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Icans(o))
        }
        "qnspsa" => {
            let mut o = QnSpsa::default();
            let mut fidelity = None;
            for (k, v) in &items {
                match k.as_str() {
                    "a" => o.a = option_number(k, v)?,
                    "c" => o.c = option_number(k, v)?,
                    "big_a" => o.big_a = option_number(k, v)?,
                    "alpha" => o.alpha = option_number(k, v)?,
                    "gamma" => o.gamma = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "seed" => o.seed = option_seed(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    "resamplings" => o.resamplings = option_count(k, v)?,
                    "regularization" => o.regularization = option_number(k, v)?,
                    "fidelity" => {
                        if !v.is_callable() {
                            return Err(PyValueError::new_err(
                                "option `fidelity` must be a callable fidelity(x, y) -> float",
                            ));
                        }
                        fidelity = Some(v.clone().unbind());
                    }
                    _ => {
                        return Err(unknown(
                            k,
                            "a, c, big_a, alpha, gamma, max_iterations, seed, bounds, resamplings, regularization, fidelity",
                        ))
                    }
                }
            }
            let fidelity = fidelity.ok_or_else(|| {
                PyValueError::new_err(
                    "method \"qnspsa\" needs fidelity=callable(x, y) -> float, for example lambda x, y: qcore.fidelity(circuit, x, y)",
                )
            })?;
            Ok(AnyOptimizer::QnSpsa(o, fidelity))
        }
        "cobyla" => {
            let mut o = Cobyla::default();
            let mut error = ConstraintError::default();
            for (k, v) in &items {
                match k.as_str() {
                    "initial_radius" => o.initial_radius = option_number(k, v)?,
                    "final_radius" => o.final_radius = option_number(k, v)?,
                    "max_evaluations" => o.max_evaluations = option_count(k, v)?,
                    "feasibility_tolerance" => o.feasibility_tolerance = option_number(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    "constraints" => {
                        let (constraints, kept) = option_constraints(v)?;
                        o.constraints = Some(constraints);
                        error = kept;
                    }
                    _ => {
                        return Err(unknown(
                            k,
                            "initial_radius, final_radius, max_evaluations, feasibility_tolerance, bounds, constraints",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Cobyla(o, error))
        }
        "cma_es" => {
            let mut o = CmaEs::default();
            for (k, v) in &items {
                match k.as_str() {
                    "initial_step" => o.initial_step = option_number(k, v)?,
                    "population" => o.population = option_optional_count(k, v)?,
                    "max_evaluations" => o.max_evaluations = option_optional_count(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "step_tolerance" => o.step_tolerance = option_number(k, v)?,
                    "seed" => o.seed = option_seed(k, v)?,
                    "return_mean" => o.return_mean = option_bool(k, v)?,
                    "bounds" => o.bounds = Some(option_bounds(v)?),
                    _ => {
                        return Err(unknown(
                            k,
                            "initial_step, population, max_evaluations, value_tolerance, step_tolerance, seed, return_mean, bounds",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::CmaEs(o))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown method \"{other}\"; expected \"gradient_descent\", \"adam\", \"lbfgs\", \"spsa\", \"nelder_mead\", \"qng\", \"newton\", \"newton_cg\", \"trust_ncg\", \"lbfgs_b\", \"icans\", \"qnspsa\", \"cobyla\" or \"cma_es\""
        ))),
    }
}

/// Minimizes `fun` from `x0` and returns an `OptimizeResult`.
///
/// `fun(x)` takes a list of floats and returns a float, or with `jac=True` a
/// `(value, gradient)` pair, so `lambda x: qcore.gradient(circuit, terms, x)` is a valid
/// `fun`. `method` is `"gradient_descent"` (with `momentum`), `"adam"`, `"lbfgs"`,
/// `"spsa"`, `"nelder_mead"`, `"qng"`, `"newton"`, `"newton_cg"`, `"trust_ncg"`,
/// `"lbfgs_b"`, `"icans"`, `"qnspsa"`, `"cobyla"` or `"cma_es"`; `jac` defaults to `True`
/// for every method but `"spsa"`, `"nelder_mead"`, `"qnspsa"`, `"cobyla"` and `"cma_es"`,
/// which never read a gradient. The options are the keyword names
/// of the method (`learning_rate`, `momentum`, `beta1`, `beta2`, `epsilon`, `memory`,
/// `max_line_search_steps`, `a`, `c`, `big_a`, `alpha`, `gamma`, `seed`, and for all
/// `max_iterations`, `gradient_tolerance` and `value_tolerance` except SPSA's,
/// Nelder–Mead's, COBYLA's and CMA-ES's); an unknown method or option is a `ValueError`,
/// and an exception in `fun` propagates unchanged.
///
/// `bounds=[(lower, upper), ...]`, with `None` for an open side, keeps every evaluated
/// point in the box for `"gradient_descent"`, `"adam"`, `"spsa"`, `"nelder_mead"`,
/// `"lbfgs_b"` and `"cma_es"` (a start outside it is a `ValueError`; `"lbfgs"` takes no
/// bounds). `"lbfgs"` takes `line_search="armijo"` (the default) or `"strong_wolfe"`. `"spsa"` takes
/// `resamplings` (perturbations averaged per step, default 1) and gain calibration,
/// which runs when `calibration_steps > 0` with `target_magnitude` (default 0.1) and its
/// own `calibration_seed` (default 0). `"nelder_mead"` follows SciPy's algorithm with
/// `adaptive`, `xatol`, `fatol`, `max_iterations`, `max_evaluations` and
/// `initial_simplex`. Every addition is off by default, so a run without these options
/// gives the same result as before. A run is deterministic: the same `fun`, `x0` and
/// options give the same result, and the only randomness of SPSA and CMA-ES is `seed`
/// (and SPSA's `calibration_seed`).
///
/// `"qng"` (quantum natural gradient) solves `(g + regularization · I) d = gradient` and
/// steps to `x − learning_rate · d`, or with `backtracking=True` halves the step from
/// `learning_rate` until the Armijo condition holds; its `fun` returns
/// `(value, gradient, metric)`, so `lambda x: qcore.metric_evaluation(circuit, terms, x)`
/// is a valid `fun`, and it takes `learning_rate` (default 0.1), `regularization`
/// (1e-3), `backtracking` (`False`), `max_line_search_steps` (30) and `max_iterations`
/// (1000). With `pass_request=True` it also takes `metric` (`"full"`, `"block"` or
/// `"diag"`: the part of the metric each request asks for), `value_shots`,
/// `gradient_shots` (shots per component) and `metric_shots` (each `None`: the cost
/// chooses) and `shot_budget` (stop with `reason="shot_budget"` before an iteration whose
/// predicted shots, the previous iteration's spend, would pass it; the cost must report
/// shots, else `ValueError`); a shot option without `pass_request=True` is a
/// `ValueError`. `absolute_metric=True` solves `(|g| + regularization · I) d = gradient`
/// with `|g|` from `g`'s eigendecomposition, so an indefinite sampled metric still gives
/// a step. `"newton"` (damped Newton) adds a multiple of the identity to the Hessian until
/// its Cholesky factorisation succeeds and backtracks from a full step on the Armijo
/// condition; its `fun` returns `(value, gradient, hessian)`, so
/// `lambda x: qcore.hessian(circuit, terms, x)` is a valid `fun`, and it takes
/// `max_line_search_steps` (30) and `max_iterations` (100). The matrix is a `(P, P)`
/// NumPy array or nested lists, of which only the lower triangle is read; neither method
/// takes `bounds` or `jac=False`, and a `fun` that returns a pair is a `ValueError`.
///
/// `"newton_cg"` (SciPy's `Newton-CG`) solves each Newton step by truncated conjugate
/// gradients and takes a Wolfe line search; it takes `max_iterations` (1000),
/// `step_tolerance` (1e-5: stops with `reason="step_tolerance"` when the step's 1-norm
/// is at most `P · step_tolerance`), `gradient_tolerance` (1e-8, max-norm; 0 turns it
/// off), `value_tolerance` (0), `max_cg_iterations` (`None`: `20·P`), `armijo` (1e-4)
/// and `curvature` (0.9). `"trust_ncg"` (SciPy's `trust-ncg`) solves each step by
/// Steihaug's conjugate gradients inside a trust region; it takes `initial_radius` (1),
/// `max_radius` (1000), `eta` (0.15, in `[0, 0.25)`), `max_iterations` (1000),
/// `gradient_tolerance` (1e-4, on the gradient's 2-norm) and `value_tolerance` (0). Both
/// read only Hessian–vector products of the lower triangle; their `fun` returns
/// `(value, gradient, hessian)` as for `"newton"`, and neither takes `bounds` or
/// `jac=False`. `"lbfgs_b"` (SciPy's `L-BFGS-B`) is limited-memory BFGS with box
/// bounds; its `fun` returns `(value, gradient)` (`jac=False` is a `ValueError`), and it
/// takes `memory` (10), `max_iterations` (15000), `max_evaluations` (15000: stops with
/// `reason="max_evaluations"` once the calls exceed it), `gradient_tolerance` (1e-5, on
/// the projected gradient's max-norm), `value_tolerance` (2.220446049250313e-9, SciPy's
/// relative reduction test, on by default), `max_line_search_steps` (20) and `bounds`.
/// Options out of range (for example `eta=0.3` or `armijo >= curvature`) are a
/// `ValueError` with SciPy's condition.
///
/// With `pass_request=True`, every method calls `fun(x, request)` with a `Request`
/// saying what the call needs (the gradient, metric or Hessian, and shots), so a costly
/// `fun` computes only that; `qcore.exact_cost` and `qcore.shot_cost` build such a
/// `fun`. Any `fun` may return an `Evaluation` in place of a tuple; `shots` then sums
/// the shots each `Evaluation` reports.
///
/// `"icans"` (iCANS) is gradient descent that picks each parameter's gradient shots per
/// iteration from running averages of the gradient and its per-shot variance. It needs
/// `pass_request=True` and a `fun` returning an `Evaluation` with
/// `gradient_std_errors` (`qcore.shot_cost`'s does), and takes `lipschitz` (required: a
/// Lipschitz constant of the gradient; `Σ|c_k|` bounds it for Pauli rotations),
/// `learning_rate` (0.1, below `2 / lipschitz`), `min_shots` (2), `mu` (0.99), `bias`
/// (1e-6), `value_shots` (100), `max_iterations` (100) and `shot_budget` (`None`: stops
/// with `reason="shot_budget"` before the requested shots, final evaluation included,
/// would pass it). Over `shot_cost(..., allocation="sampled")` it is Rosalin.
/// `"qnspsa"` (quantum-natural SPSA) preconditions SPSA's step by a running estimate of
/// the metric from four fidelities per iteration; it takes SPSA's options without
/// calibration, `regularization` (1e-2) and a required `fidelity=callable(x, y)`, for
/// example `lambda x, y: qcore.fidelity(circuit, x, y)`; its `fun` returns a float.
///
/// `"cobyla"` (SciPy 1.15.3's `COBYLA`) minimizes under constraints without a gradient, by
/// linear models of the cost and the constraints in a shrinking trust region; its `fun`
/// returns a float. `constraints` is a list of SciPy's dictionaries
/// `{"type": "ineq", "fun": g}` (every value of `g(x)` at least 0) and
/// `{"type": "eq", "fun": h}` (every value of `h(x)` zero, as the two inequalities
/// `h(x) >= 0` and `-h(x) >= 0`), whose functions take a list of floats and return a float
/// or a sequence of floats; an exception in one propagates unchanged. It also takes
/// `initial_radius` (1, a reasonable first change of every parameter), `final_radius`
/// (1e-4, roughly the accuracy in `x`), `max_evaluations` (1000, at least `P + 1`),
/// `feasibility_tolerance` (2e-4, the largest violation of a converged result) and
/// `bounds`. **Bounds and constraints hold at the end, not during the run: unlike the
/// other methods with `bounds`, `"cobyla"` evaluates `fun` outside the box**, though `x0`
/// must lie in it. `OptimizeResult.max_violation` is the violation at the returned `x`. A
/// run that reaches `final_radius` ends with `reason="radius_tolerance"`, or
/// `"infeasible"` when no evaluated point is within the tolerance; `converged=False` with
/// `"radius_tolerance"` means that `x` is an earlier point within the tolerance, which can
/// be far from the minimum. A smaller `final_radius` is the remedy for both.
///
/// `"cma_es"` (CMA-ES, the covariance matrix adaptation evolution strategy) draws a
/// population of points per generation from a normal distribution and moves the
/// distribution towards the better ones. Only the ranking of the costs enters, so it suits
/// a `fun` that is noisy or has no gradient; with exact gradients `"lbfgs"` needs far fewer
/// evaluations. Its `fun` returns a float. It takes `initial_step` (0.5, the first standard
/// deviation of every parameter: about a third of the distance within which the minimum is
/// expected), `population` (`None`: `4 + floor(3 ln P)`; at least 4, and larger helps with
/// noise and local minima), `max_evaluations` (`None`: `100 λ + 150 (P + 3)² √λ` for a
/// population `λ`, 21588 for 4 parameters: set it for a noisy `fun`, whose run goes on long
/// after the noise hides all progress), `value_tolerance` (1e-12, the spread of the recent
/// costs), `step_tolerance` (1e-11, the standard deviation of every parameter), `seed` (0),
/// `return_mean` (`False`) and `bounds`, which no evaluation leaves. It returns the best
/// evaluated point with the cost seen there, which is biased low for a noisy `fun`; with
/// `return_mean=True` it ends with one more evaluation, at the final mean of the
/// distribution, and returns that. `reason="diverged"` means that `fun` has no minimum or
/// that `initial_step` was far too small.
#[pyfunction]
#[pyo3(signature = (fun, x0, method = "lbfgs", jac = None, pass_request = false, **options))]
fn minimize(
    fun: &Bound<'_, PyAny>,
    x0: Vec<f64>,
    method: &str,
    jac: Option<bool>,
    pass_request: bool,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyOptimizeResult> {
    let py = fun.py();
    let optimizer = optimizer_for(method, options)?;
    if matches!(optimizer, AnyOptimizer::Icans(_)) && !pass_request {
        return Err(PyValueError::new_err(
            "method \"icans\" needs pass_request=True: fun(x, request) must return a qcore.Evaluation with gradient_std_errors",
        ));
    }
    if let AnyOptimizer::Qng(o) = &optimizer {
        let shot_option = o.value_shots.is_some()
            || o.gradient_shots.is_some()
            || o.metric_shots.is_some()
            || o.shot_budget.is_some()
            || o.metric != MetricApprox::Full;
        if shot_option && !pass_request {
            return Err(PyValueError::new_err(
                "method \"qng\" options metric, value_shots, gradient_shots, metric_shots and shot_budget need pass_request=True: fun(x, request) reads them from the request",
            ));
        }
    }
    let second_order = match &optimizer {
        AnyOptimizer::Qng(_) => Some("metric"),
        AnyOptimizer::Newton(_) | AnyOptimizer::NewtonCg(_) | AnyOptimizer::TrustNcg(_) => {
            Some("hessian")
        }
        _ => None,
    };
    if let (Some(matrix), Some(false)) = (second_order, jac) {
        return Err(PyValueError::new_err(format!(
            "method \"{method}\" needs jac=True: fun must return (value, gradient, {matrix})"
        )));
    }
    if let (AnyOptimizer::LbfgsB(_), Some(false)) = (&optimizer, jac) {
        return Err(PyValueError::new_err(format!(
            "method \"{method}\" needs jac=True: fun must return (value, gradient)"
        )));
    }
    let jac = jac.unwrap_or(!matches!(
        method,
        "spsa" | "nelder_mead" | "qnspsa" | "cobyla" | "cma_es"
    ));
    let mut cost = |x: &[f64], request: &Request| -> PyResult<Evaluation> {
        let point = PyList::new(py, x)?;
        let out = if pass_request {
            let request = PyRequest {
                inner: request.clone(),
            };
            fun.call1((point, request))?
        } else {
            fun.call1((point,))?
        };
        if let Ok(e) = out.cast::<PyEvaluation>() {
            return Ok(e.get().inner.clone());
        }
        if let Some(matrix) = second_order {
            let expected = || {
                PyValueError::new_err(format!(
                    "method \"{method}\": fun must return (value, gradient, {matrix}) with {matrix} a (P, P) array of numbers"
                ))
            };
            let (value, gradient, m): (f64, Vec<f64>, Bound<'_, PyAny>) =
                out.extract().map_err(|_| expected())?;
            let m = square_matrix(&m).ok_or_else(expected)?;
            Ok(if matrix == "metric" {
                Evaluation::with_metric(value, gradient, m)
            } else {
                Evaluation::with_hessian(value, gradient, m)
            })
        } else if jac {
            let (value, gradient): (f64, Vec<f64>) = out.extract().map_err(|_| {
                PyValueError::new_err("with jac=True, fun must return (value, gradient)")
            })?;
            Ok(Evaluation::with_gradient(value, gradient))
        } else {
            let value: f64 = out
                .extract()
                .map_err(|_| PyValueError::new_err("with jac=False, fun must return a float"))?;
            Ok(Evaluation::value_only(value))
        }
    };
    let result = match &optimizer {
        AnyOptimizer::GradientDescent(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Adam(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Lbfgs(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Spsa(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::NelderMead(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Qng(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Newton(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::NewtonCg(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::TrustNcg(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::LbfgsB(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::Icans(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::CmaEs(o) => o.minimize_requested(&mut cost, &x0),
        AnyOptimizer::QnSpsa(o, fidelity) => {
            let fidelity = fidelity.bind(py);
            let mut f = |x: &[f64], y: &[f64]| -> PyResult<f64> {
                fidelity
                    .call1((PyList::new(py, x)?, PyList::new(py, y)?))?
                    .extract::<f64>()
                    .map_err(|_| PyValueError::new_err("fidelity(x, y) must return a float"))
            };
            o.minimize_with_fidelity_requested(&mut cost, &mut f, &x0)
        }
        AnyOptimizer::Cobyla(o, error) => {
            let result = o.minimize_requested(&mut cost, &x0);
            if let Some(e) = error.lock().unwrap_or_else(PoisonError::into_inner).take() {
                return Err(e);
            }
            result
        }
    }
    .map_err(|e| match e {
        OptimizeError::Cost(e) => e,
        other => PyValueError::new_err(other.to_string()),
    })?;
    Ok(PyOptimizeResult {
        x: result.x,
        value: result.value,
        iterations: result.iterations,
        evaluations: result.evaluations,
        converged: result.converged,
        reason: match result.reason {
            StopReason::GradientTolerance => "gradient_tolerance",
            StopReason::ValueTolerance => "value_tolerance",
            StopReason::MaxIterations => "max_iterations",
            StopReason::SimplexTolerance => "simplex_tolerance",
            StopReason::MaxEvaluations => "max_evaluations",
            StopReason::StepTolerance => "step_tolerance",
            StopReason::ShotBudget => "shot_budget",
            StopReason::RadiusTolerance => "radius_tolerance",
            StopReason::Infeasible => "infeasible",
            StopReason::RoundingErrors => "rounding_errors",
            StopReason::Diverged => "diverged",
        },
        history_shots: result.history.iter().map(|s| s.shots).collect(),
        history: result
            .history
            .into_iter()
            .map(|s| (s.iteration, s.value, s.gradient_norm))
            .collect(),
        shots: result.shots,
        max_violation: result.max_violation,
    })
}

/// Trotter circuit for `e^{-i H time}` on `num_qubits` qubits with `steps` steps of
/// `order`: 1 for Lie–Trotter, 2 for second-order Suzuki, or an even order from 4 to 12
/// for Suzuki's recursion (rotation for rotation as Qiskit's `SuzukiTrotter`).
///
/// `terms` are dense `(label, coeff)` or sparse `(letters, qubits, coeff)`, as in
/// `expectation`, taken in order; `time` is a float or a `Param`. Identity terms are
/// left out, so the state equals Qiskit's `PauliEvolutionGate` times `e^{+i c_I t}`.
#[pyfunction]
#[pyo3(signature = (terms, num_qubits, time, steps = 1, order = 1))]
fn trotter(
    terms: Vec<PyTerm>,
    num_qubits: usize,
    time: &Bound<'_, PyAny>,
    steps: usize,
    order: usize,
) -> PyResult<PyCircuit> {
    let obs = observable(num_qubits, terms)?;
    if obs.num_qubits() != num_qubits {
        return Err(PyValueError::new_err(format!(
            "observable has {} qubits, expected {num_qubits}",
            obs.num_qubits()
        )));
    }
    let time = to_angle(time)?;
    let order = match order {
        1 => qcore_algo::TrotterOrder::First,
        2 => qcore_algo::TrotterOrder::Second,
        k => qcore_algo::TrotterOrder::Suzuki(k),
    };
    qcore_algo::trotter(&obs, time, steps, order)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Controlled form of `circuit` with one extra control qubit: control is qubit 0 and
/// circuit qubit `q` becomes qubit `q + 1` (as Qiskit's `QuantumCircuit.control()`).
///
/// Parametric angles stay parametric; measurements, resets and control flow raise
/// `ValueError`.
#[pyfunction]
fn controlled(circuit: &PyCircuit) -> PyResult<PyCircuit> {
    qcore_algo::controlled(&circuit.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Quantum phase-estimation circuit for `unitary` with `num_evaluation` evaluation
/// qubits.
///
/// Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
/// with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
/// measurement included. Uses Qiskit's bit order (evaluation qubit 0 is the most
/// significant bit of the phase, so count keys equal Qiskit's); decode an outcome with
/// `phase_from_bits`.
#[pyfunction]
fn phase_estimation(num_evaluation: usize, unitary: &PyCircuit) -> PyResult<PyCircuit> {
    qcore_algo::phase_estimation(num_evaluation, &unitary.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Quantum phase-estimation circuit with caller-supplied powers `powers[j] = U^{2^j}`.
///
/// Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
/// with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
/// measurement included. Uses Qiskit's bit order (count keys equal Qiskit's); decode an
/// outcome with `phase_from_bits`.
#[pyfunction]
fn phase_estimation_powers(
    num_evaluation: usize,
    powers: Vec<PyRef<'_, PyCircuit>>,
) -> PyResult<PyCircuit> {
    let powers: Vec<Circuit> = powers.iter().map(|c| c.inner.clone()).collect();
    qcore_algo::phase_estimation_powers(num_evaluation, &powers)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Iterative phase-estimation circuit: the `num_bits` bits of the phase read one at a
/// time through a single ancilla, with `powers[j] = U^{2^j}` as in
/// `phase_estimation_powers`.
///
/// Qubit 0 is the ancilla and the target register follows, starting in `|0…0⟩`; the
/// circuit has `num_bits` classical bits and measures and resets the ancilla itself, with
/// classically conditioned phase corrections. Clbit `j` holds the same bit as in
/// `phase_estimation`, so count keys and their probabilities match it key for key; decode
/// an outcome with `phase_from_bits`.
#[pyfunction]
fn iterative_phase_estimation(
    num_bits: usize,
    powers: Vec<PyRef<'_, PyCircuit>>,
) -> PyResult<PyCircuit> {
    let powers: Vec<Circuit> = powers.iter().map(|c| c.inner.clone()).collect();
    qcore_algo::iterative_phase_estimation(num_bits, &powers)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// As `iterative_phase_estimation`, with `prep` (a circuit on the target register)
/// applied to the target register first.
#[pyfunction]
fn iterative_phase_estimation_from(
    num_bits: usize,
    prep: &PyCircuit,
    powers: Vec<PyRef<'_, PyCircuit>>,
) -> PyResult<PyCircuit> {
    let powers: Vec<Circuit> = powers.iter().map(|c| c.inner.clone()).collect();
    qcore_algo::iterative_phase_estimation_from(num_bits, &prep.inner, &powers)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Decodes an evaluation register value `bits` into the phase `k / 2**num_evaluation`.
///
/// `bits` is the evaluation register value (bit `j` is clbit `j`, i.e. evaluation
/// qubit `j`), in Qiskit's bit order: for example `int("110", 2)` gives `0.375` for 3
/// evaluation qubits.
#[pyfunction]
fn phase_from_bits(bits: u64, num_evaluation: usize) -> PyResult<f64> {
    qcore_algo::phase_from_bits(bits, num_evaluation).map_err(value_error)
}

/// Simon circuit for the hidden string `secret` (non-zero, below `2**n`).
///
/// Input qubits are `0..n`, output qubits `n..2n`, and the `n` classical bits are for the
/// input register; no measurement is included. The oracle is `f(x) = x XOR x_j * secret`
/// with `j` the lowest set bit of `secret`. Sample the input register with `run`, then
/// give the distinct non-zero outcomes (as integers) to `simon_recover`. A zero secret
/// raises `ValueError`: the function would not be two-to-one.
#[pyfunction]
fn simon(n: usize, secret: u64) -> PyResult<PyCircuit> {
    qcore_algo::simon(n, secret)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// The non-zero string orthogonal (mod 2) to every sample, or `None`.
///
/// `samples` are outcomes of the input register as integers (a count key `"101"` is
/// `int("101", 2)`). `None` means the samples do not determine the string yet: they span
/// fewer than `n - 1` dimensions, or all `n`. Raises `ValueError` for an invalid `n` or a
/// sample that does not fit in `n` bits.
#[pyfunction]
fn simon_recover(n: usize, samples: Vec<u64>) -> PyResult<Option<u64>> {
    qcore_algo::simon_recover(n, &samples).map_err(value_error)
}

/// Phase oracle on `num_qubits` qubits that flips the sign of each basis state in `good`.
///
/// Qubit `q` is bit `q` of a state. The circuit holds no measurement, so `controlled` and
/// `grover_operator` accept it. Raises `ValueError` for an empty or duplicated list or a
/// state that does not fit.
#[pyfunction]
fn good_state_oracle(num_qubits: usize, good: Vec<u64>) -> PyResult<PyCircuit> {
    qcore_algo::good_state_oracle(num_qubits, &good)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// The Grover operator `Q = A (2|0><0| - I) A^dagger chi` on the state qubits, with the
/// sign written into the circuit so its eigenphases are `+-2*theta` where
/// `a = sin(theta)**2` is the probability of a good outcome.
///
/// `state_prep` is `A` and `oracle` the phase oracle `chi`, both on the same qubits;
/// either holding a measurement, reset or control flow raises `ValueError`.
#[pyfunction]
fn grover_operator(state_prep: &PyCircuit, oracle: &PyCircuit) -> PyResult<PyCircuit> {
    qcore_algo::grover_operator(&state_prep.inner, &oracle.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// `state_prep`, then `grover_operator` applied `k` times, with one classical bit per
/// qubit and no measurement; the caller measures and decides which outcomes are good.
/// The good outcome has probability `sin((2k + 1) * theta)**2`. Feed the counts to `mlae`.
#[pyfunction]
fn grover_power(state_prep: &PyCircuit, oracle: &PyCircuit, k: usize) -> PyResult<PyCircuit> {
    qcore_algo::grover_power(&state_prep.inner, &oracle.inner, k)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Amplitude estimation: `state_prep`, then phase estimation of the Grover operator with
/// `num_evaluation` evaluation qubits.
///
/// Evaluation qubits are `0..num_evaluation`, the state qubits follow, and there are
/// `num_evaluation` classical bits (no measurement included). Read an outcome with
/// `amplitude_from_bits`.
#[pyfunction]
fn amplitude_estimation(
    num_evaluation: usize,
    state_prep: &PyCircuit,
    oracle: &PyCircuit,
) -> PyResult<PyCircuit> {
    qcore_algo::amplitude_estimation(num_evaluation, &state_prep.inner, &oracle.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Decodes an evaluation register value `bits` of `amplitude_estimation` into the
/// amplitude estimate `sin(pi * phase)**2`, with `phase` as `phase_from_bits` reads it.
#[pyfunction]
fn amplitude_from_bits(bits: u64, num_evaluation: usize) -> PyResult<f64> {
    qcore_algo::amplitude_from_bits(bits, num_evaluation).map_err(value_error)
}

/// The outcome of `mlae`: `theta`, `amplitude` and `std_error`.
#[pyclass(name = "AmplitudeEstimate", module = "qcore", frozen)]
struct PyAmplitudeEstimate {
    /// The angle `theta` in `[0, pi/2]` with `amplitude = sin(theta)**2`.
    #[pyo3(get)]
    theta: f64,
    /// The amplitude estimate `sin(theta)**2`.
    #[pyo3(get)]
    amplitude: f64,
    /// Cramer-Rao bound on the amplitude's standard error; 0 at amplitude 0 or 1.
    #[pyo3(get)]
    std_error: f64,
}

#[pymethods]
impl PyAmplitudeEstimate {
    fn __repr__(&self) -> String {
        format!(
            "AmplitudeEstimate(theta={}, amplitude={}, std_error={})",
            self.theta, self.amplitude, self.std_error
        )
    }
}

/// Maximum-likelihood amplitude estimate from good-outcome counts at several Grover
/// powers.
///
/// `data` is a list of `(k, shots, hits)`: `hits` of `shots` runs of `grover_power(k)`
/// ended in a good state. The result is a pure function of `data` (no randomness). Include
/// `k = 0`: data at a single power `k > 0` cannot tell `theta` from its aliases. Raises
/// `ValueError` for empty data, zero shots or more hits than shots.
#[pyfunction]
fn mlae(data: Vec<(usize, u64, u64)>) -> PyResult<PyAmplitudeEstimate> {
    let data: Vec<qcore_algo::PowerCount> = data
        .into_iter()
        .map(|(k, shots, hits)| qcore_algo::PowerCount { k, shots, hits })
        .collect();
    qcore_algo::mlae(&data)
        .map(|e| PyAmplitudeEstimate {
            theta: e.theta,
            amplitude: e.amplitude,
            std_error: e.std_error,
        })
        .map_err(value_error)
}

/// `2 * ceil(log2(n))`, the number of evaluation qubits that guarantees the
/// continued-fraction step of `order_from_bits` (12 qubits in all for `n = 15`).
#[pyfunction]
fn default_evaluation_qubits(n: u64) -> usize {
    qcore_algo::default_evaluation_qubits(n)
}

/// Circuit for the permutation `|y> -> |c * y mod n>` (identity for `y >= n`) on
/// `ceil(log2(n))` qubits.
///
/// Raises `ValueError` unless `3 <= n < 2**32`, `1 <= c < n` and `gcd(c, n) == 1`.
#[pyfunction]
fn modular_multiplier(c: u64, n: u64) -> PyResult<PyCircuit> {
    qcore_algo::modular_multiplier(c, n)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Order finding for `a` modulo `n` with `num_evaluation` evaluation qubits.
///
/// Qubits `0..num_evaluation` evaluate, the next `ceil(log2(n))` hold the target register
/// (starting in `|1>`), and there are `num_evaluation` classical bits for the evaluation
/// register (no measurement included). Raises `ValueError` unless `3 <= n < 2**32`,
/// `1 < a < n` and `gcd(a, n) == 1`. Read an outcome with `order_from_bits`;
/// `default_evaluation_qubits(n)` is a safe size.
#[pyfunction]
fn order_finding(a: u64, n: u64, num_evaluation: usize) -> PyResult<PyCircuit> {
    qcore_algo::order_finding(a, n, num_evaluation)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Order finding for `a` modulo `n` with one control qubit, read `num_evaluation` times.
///
/// Qubit 0 is the control, measured and reset after each bit; the next `ceil(log2(n))`
/// hold the target register (starting in `|1>`), so 35 needs 7 qubits where
/// `order_finding` needs 18. The measurements are part of the circuit, and classical bit
/// `j` has the probabilities of evaluation qubit `j` of `order_finding`, so
/// `order_from_bits` reads an outcome of either. Raises `ValueError` as `order_finding`
/// does.
#[pyfunction]
fn iterative_order_finding(a: u64, n: u64, num_evaluation: usize) -> PyResult<PyCircuit> {
    qcore_algo::iterative_order_finding(a, n, num_evaluation)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// The order `r` (`a**r % n == 1`) suggested by one measurement `bits` of the evaluation
/// register, or `None` when the continued fractions give no valid order.
///
/// `bits` is read as `phase_from_bits` reads it. Raises `ValueError` for an invalid `a`
/// or `n`, an invalid `num_evaluation`, or `bits` that does not fit in it.
#[pyfunction]
fn order_from_bits(bits: u64, num_evaluation: usize, a: u64, n: u64) -> PyResult<Option<u64>> {
    qcore_algo::order_from_bits(bits, num_evaluation, a, n).map_err(value_error)
}

/// The two non-trivial factors `(p, q)` of `n` (ascending) that the order `r` of `a`
/// gives, or `None` when `r` is odd, wrong, or yields only trivial factors.
///
/// Raises `ValueError` for an invalid `a` or `n`.
#[pyfunction]
fn factors_from_order(a: u64, r: u64, n: u64) -> PyResult<Option<(u64, u64)>> {
    qcore_algo::factors_from_order(a, r, n).map_err(value_error)
}

/// QAOA MaxCut ansatz; parameters are `[γ_0..γ_{p-1}, β_0..β_{p-1}]`.
#[pyfunction]
fn qaoa_maxcut(n: usize, edges: Vec<(usize, usize, f64)>, reps: usize) -> PyResult<PyCircuit> {
    qcore_algo::qaoa_maxcut(n, &edges, reps)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// The cut-value observable `Σ w/2 (I − Z_i Z_j)` as `(label, coeff)` pairs.
#[pyfunction]
fn maxcut_observable(n: usize, edges: Vec<(usize, usize, f64)>) -> PyResult<Vec<(String, f64)>> {
    let obs = qcore_algo::maxcut_observable(n, &edges).map_err(value_error)?;
    Ok(obs.terms().iter().map(|(c, p)| (p.label(), *c)).collect())
}

/// A live quantum state driven step by step (for games and interactive programs).
///
/// `apply(circuit)` queues a unitary circuit, or runs a circuit with measurements at
/// once and returns its classical bits; `measure` and `reset` collapse the state;
/// `probabilities`, `statevector`, `probability`, `expectation`, `expectation_values`
/// and `sample` peek without collapsing. The same `seed` and the same calls give the same outcomes.
///
/// Each `apply` gets its own register, which starts all `False`, and its variables
/// start at their `init`, unless `share` gave the session a register and variables kept
/// across calls: then a later call can branch on an earlier call's outcome or on a
/// counter it keeps (`circuit`, `register`, `set_register`, `value`, `set_value`).
///
/// With `noise`, the session is one noisy trajectory: every gate it runs gets the
/// model's error, and readout errors flip the bits `measure` and `apply` report (not
/// the state). Peeks show the trajectory's current state.
///
/// With `method="mps"` the state is a matrix-product state: sessions of hundreds of
/// qubits work while entanglement stays low. `expectation` and `expectation_values` take
/// observables of any width (sparse terms save writing full-width labels);
/// `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64, and
/// `truncation()` reports how far truncation (`max_bond`, `truncation_threshold`, as in
/// `run_mps`) moved the state.
///
/// With `method="density_matrix"` (at most 14 qubits) the state is the density matrix
/// ρ, the exact average over noisy trajectories: gate errors are channels and draw
/// nothing, `measure` draws an outcome and projects ρ, `reset` is a channel, peeks
/// show ρ (`expectation` is `Tr(ρO)`), `density_matrix()` returns it, and
/// `statevector()` raises `ValueError` (a mixed state has no amplitudes).
///
/// With `method="stabilizer"` (at most 10 000 qubits) the state is a stabilizer
/// tableau: `apply` raises `ValueError` for a circuit that is not Clifford (the
/// session is unchanged), and `noise` may hold Pauli and readout errors only.
/// `probability`, `expectation` and `expectation_values` are exact at any size (sparse
/// terms such as `("ZZ", [1, 2], 1.0)` save writing full-width labels);
/// `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64. A
/// tableau has no global phase, so `statevector()` makes the nonzero amplitude with the
/// smallest index real and positive.
#[pyclass(name = "Session", module = "qcore")]
struct PySession {
    inner: qcore_rt::Session,
}

impl PySession {
    /// The id of `var` when it is one of the shared variables: the same id, name, type
    /// and initial value as the session's declaration, as `apply` requires of a
    /// circuit's variables.
    fn shared_var(&self, var: &PyVar) -> PyResult<Var> {
        let shared = self.inner.circuit();
        match shared.vars().get(var.id as usize) {
            Some(d) if d.name == var.name && d.ty == var.ty && d.init == var.init => {
                Ok(Var(var.id))
            }
            _ => Err(value_error(format!(
                "variable {:?} is not one of the session's shared variables: call share first, \
                 and take it from the template or Session.circuit()",
                var.name
            ))),
        }
    }
}

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (num_qubits, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None))]
    fn new(
        num_qubits: usize,
        seed: u64,
        noise: Option<&PyNoiseModel>,
        method: &str,
        max_bond: Option<usize>,
        truncation_threshold: Option<f64>,
    ) -> PyResult<Self> {
        check_mps_only(method, max_bond, truncation_threshold)?;
        let noise = noise.map(|n| n.inner.clone());
        match (method, noise) {
            ("statevector", Some(n)) => {
                qcore_rt::Session::with_noise(num_qubits, seed, SimOptions::default(), n)
            }
            ("statevector", None) => qcore_rt::Session::new(num_qubits, seed),
            ("mps", noise) => qcore_rt::Session::with_mps(
                num_qubits,
                seed,
                mps_options(max_bond, truncation_threshold),
                noise,
            ),
            ("density_matrix", noise) => qcore_rt::Session::with_density_matrix(
                num_qubits,
                seed,
                SimOptions::default(),
                noise,
            ),
            ("stabilizer", noise) => qcore_rt::Session::with_stabilizer(num_qubits, seed, noise),
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "unknown method {other:?}: use \"statevector\", \"stabilizer\", \"mps\" or \"density_matrix\""
                )))
            }
        }
        .map(|inner| PySession { inner })
        .map_err(value_error)
    }

    /// For an MPS session, how much truncation the state has needed so far (a dict as
    /// returned by `run_mps`); `None` for the other methods.
    fn truncation<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.truncation().map_err(value_error)? {
            Some(r) => Ok(Some(report_dict(py, &r)?)),
            None => Ok(None),
        }
    }

    /// The number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies a bound circuit on the session's qubits; returns its classical bits
    /// (`False` where nothing measured into them).
    ///
    /// With `qubits`, the circuit may be narrower than the session: its qubit `i` acts
    /// on session qubit `qubits[i]` (distinct, one per circuit qubit), and noise rules
    /// name session qubits.
    ///
    /// After `share`, the circuit starts from the shared register and variables and
    /// writes them back when the call succeeds (see `share`); the bits it returns are
    /// its own clbits, read after the call.
    #[pyo3(signature = (circuit, qubits = None))]
    fn apply(&mut self, circuit: &PyCircuit, qubits: Option<Vec<usize>>) -> PyResult<Vec<bool>> {
        match qubits {
            None => self.inner.apply(&circuit.inner),
            Some(qubits) => self.inner.apply_on(&circuit.inner, &qubits),
        }
        .map_err(value_error)
    }

    /// Gives the session a classical register and variables kept across `apply` calls:
    /// the clbits and `Circuit.vars` of `template` (its qubits and ops are ignored), or
    /// `clbits` bits and no variables. The register starts all `False` and each variable
    /// at its `init`; calling `share` again replaces them.
    ///
    /// From then on, a circuit given to `apply` whose clbits are at most the shared
    /// register's (its clbit `i` is shared clbit `i`) and whose variables are the first
    /// shared ones (build it with `circuit()`) starts from their current values, and its
    /// measurements and stores are written back when the call succeeds; a failed call
    /// leaves them as they were. A circuit with no clbits and no variables always fits;
    /// any other raises `ValueError` before anything runs. `measure` and `reset` never
    /// touch the shared state.
    #[pyo3(signature = (template = None, *, clbits = None))]
    fn share(&mut self, template: Option<&PyCircuit>, clbits: Option<usize>) -> PyResult<()> {
        match (template, clbits) {
            (Some(t), None) => self.inner.share_classical_of(&t.inner),
            (None, Some(n)) => self.inner.share_classical(n, &[]),
            (Some(_), Some(_)) => {
                return Err(value_error(
                    "share takes a template circuit or clbits=, not both",
                ))
            }
            (None, None) => {
                return Err(value_error("share needs a template circuit or clbits="));
            }
        }
        .map_err(value_error)
    }

    /// An empty circuit of the session's width with the shared clbits and variables
    /// (the template's `Var` objects work in it), to build the next `apply` call;
    /// without shared state, an empty circuit without clbits.
    fn circuit(&self) -> PyCircuit {
        PyCircuit {
            inner: self.inner.circuit(),
        }
    }

    /// The shared register, clbit 0 first; empty without shared state.
    #[getter]
    fn register(&self) -> Vec<bool> {
        self.inner.register().to_vec()
    }

    /// Overwrites the shared register: one bool per shared clbit (`ValueError`
    /// otherwise).
    fn set_register(&mut self, bits: Vec<bool>) -> PyResult<()> {
        let n = self.inner.register().len();
        if bits.len() != n {
            return Err(value_error(format!(
                "set_register needs {n} bits, one per shared clbit, got {}",
                bits.len()
            )));
        }
        self.inner.set_register(&bits).map_err(value_error)
    }

    /// The current value of the shared variable `var` (from the template, `circuit()`
    /// or a body of either), a `float` for a float variable and an `int` otherwise;
    /// `ValueError` when the session shares no such variable.
    fn value(&self, py: Python<'_>, var: PyRef<'_, PyVar>) -> PyResult<Py<PyAny>> {
        let ty = var.ty;
        let var = self.shared_var(&var)?;
        let bits = self.inner.value(var).map_err(value_error)?;
        classical_value(py, ty, bits)
    }

    /// Sets the shared variable `var` to `value`, which must fit its type: an `int` for a
    /// `bool` or `uint`, a number for a float (`ValueError` otherwise, and when the
    /// session shares no such variable).
    fn set_value(&mut self, var: PyRef<'_, PyVar>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let bits = classical_bits(var.ty, value)?;
        let var = self.shared_var(&var)?;
        self.inner.set_value(var, bits).map_err(value_error)
    }

    /// Measures `qubit` (collapses the state); returns the outcome.
    fn measure(&mut self, qubit: usize) -> PyResult<bool> {
        self.inner.measure(qubit).map_err(value_error)
    }

    /// Resets `qubit` to |0⟩.
    fn reset(&mut self, qubit: usize) -> PyResult<()> {
        self.inner.reset(qubit).map_err(value_error)
    }

    /// Probability of each basis state (qubit 0 = bit 0 of the index), shape
    /// `(2**num_qubits,)`.
    fn probabilities<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = self.inner.probabilities().map_err(value_error)?;
        Ok(p.into_pyarray(py))
    }

    /// The current amplitudes (qubit 0 = bit 0 of the index), shape `(2**num_qubits,)`;
    /// `ValueError` on a density-matrix session.
    fn statevector<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
        let a = self.inner.amplitudes().map_err(value_error)?;
        Ok(PyArray1::from_slice(py, a))
    }

    /// The density matrix as a `(2**n, 2**n)` array: ρ on a density-matrix session,
    /// |ψ⟩⟨ψ| otherwise. At most 14 qubits.
    fn density_matrix<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let m = self.inner.density_matrix().map_err(value_error)?;
        square(py, m)
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability(&mut self, qubit: usize) -> PyResult<f64> {
        self.inner.probability(qubit).map_err(value_error)
    }

    /// Turns `qubit` by `angle` with `"RX"`, `"RY"`, `"RZ"` or `"P"` only where every qubit
    /// in `controls` is 1; elsewhere nothing changes. One control gives a controlled
    /// rotation (`cry` and so on); `"P"` by π on two controls is `ccz`. `ValueError` for an
    /// unknown rotation, no controls, a qubit listed twice or out of range, or an angle that
    /// is not finite; the state then stays as it was.
    fn rotate_if(
        &mut self,
        rotation: &str,
        controls: Vec<usize>,
        qubit: usize,
        angle: f64,
    ) -> PyResult<()> {
        let kind = register::Rotation::from_name(rotation).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown rotation {rotation:?}: expected RX, RY, RZ or P"
            ))
        })?;
        register::rotate_if(&mut self.inner, kind, &controls, qubit, angle).map_err(value_error)
    }

    /// Gives `qubits`, which must be in |0⟩, the odds `weights[i] / sum(weights)` for
    /// outcome `i`, where bit `j` of `i` is `qubits[j]`; weights left out are zero.
    /// `ValueError` for a qubit in use (as for every refusal here, the odds stay as they
    /// were, but checking a qubit reads the state, which runs the queued gates), for too
    /// few qubits for the weights, and for weights that are negative, not finite or all
    /// zero.
    fn prepare(&mut self, qubits: Vec<usize>, weights: Vec<f64>) -> PyResult<()> {
        register::prepare(&mut self.inner, &qubits, &weights).map_err(value_error)
    }

    /// Exact probabilities of the `2**len(qubits)` outcomes on `qubits`, numbered as in
    /// `prepare`, shape `(2**len(qubits),)`.
    fn odds<'py>(
        &mut self,
        py: Python<'py>,
        qubits: Vec<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = register::odds(&mut self.inner, &qubits).map_err(value_error)?;
        Ok(p.into_pyarray(py))
    }

    /// Correlation of the outcomes of measuring `a` and `b`: 1 if they always agree, -1
    /// if they always differ, 0 if one tells nothing about the other or either is
    /// certain.
    fn correlation(&mut self, a: usize, b: usize) -> PyResult<f64> {
        register::correlation(&mut self.inner, a, b).map_err(value_error)
    }

    /// How entangled `a` and `b` are with each other: 0 not at all, 1 fully, as in a Bell
    /// pair, in any basis (the concurrence of their two-qubit state). Counts only what the
    /// two share with each other, so each pair of a three-qubit GHZ state gives 0; on a
    /// mixed session it is what survives the noise.
    fn entanglement(&mut self, a: usize, b: usize) -> PyResult<f64> {
        register::entanglement(&mut self.inner, a, b).map_err(value_error)
    }

    /// How entangled `qubit` is with all the other qubits together: 0 when it stands
    /// alone, 1 when its own odds are 50 % but the whole is certain. Raises `ValueError` on
    /// a mixed session.
    fn entanglement_with_rest(&mut self, qubit: usize) -> PyResult<f64> {
        register::entanglement_with_rest(&mut self.inner, qubit).map_err(value_error)
    }

    /// `(x, y) = (⟨X…X⟩, ⟨YX…X⟩)` on `qubits`: how the way in which `qubits[0]` is 1
    /// stands to the way in which it is 0. `hypot(x, y)` is how strongly the two ways
    /// interfere, from 0 to 1, and the angle is the phase of the 1 way ahead of the 0
    /// way. For one qubit, `(1 + x) / 2` is the probability of 0 after an `h`.
    fn wave(&mut self, qubits: Vec<usize>) -> PyResult<(f64, f64)> {
        register::wave(&mut self.inner, &qubits).map_err(value_error)
    }

    /// Links `b`, which must be in |0⟩, to `a`: measuring both gives the same outcome
    /// with probability `agreement` in [0, 1], whatever the odds of `a`, which stay. 1
    /// links them fully, 0 makes them always differ, 0.5 leaves them unlinked.
    fn link(&mut self, a: usize, b: usize, agreement: f64) -> PyResult<()> {
        register::link(&mut self.inner, a, b, agreement).map_err(value_error)
    }

    /// Depolarizes `qubit` by `amount` in [0, 1]: its odds move towards 50 % and its
    /// links weaken, and 1 forgets it. Takes no draw. Needs `method="density_matrix"`.
    fn fade(&mut self, qubit: usize, amount: f64) -> PyResult<()> {
        self.inner.depolarize(qubit, amount).map_err(value_error)
    }

    /// A copy whose later draws come from a generator of its own, started at `seed`, to
    /// look ahead with; nothing done to one affects the other.
    fn fork(&self, seed: u64) -> PySession {
        PySession {
            inner: self.inner.fork(seed),
        }
    }

    /// The state and the generator as bytes, for `Session.restore`: from this call on,
    /// both give the same outcomes for the same calls. The bytes also load in the C,
    /// WebAssembly and Godot bindings. `ValueError` for a session with noise, shared
    /// state, or the MPS or stabilizer method.
    fn save<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.save().map_err(value_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// A session continued from the bytes of `save`, on the state-vector or
    /// density-matrix method that wrote them, without noise. `ValueError` for bytes that
    /// are not a save or are damaged.
    #[staticmethod]
    fn restore(data: &[u8]) -> PyResult<PySession> {
        let inner = qcore_rt::Session::restore(data).map_err(value_error)?;
        Ok(PySession { inner })
    }

    /// Exact `⟨ψ|O|ψ⟩` (`Tr(ρO)` on a density matrix) with `O = Σ coeff · Pauli`, the
    /// terms dense `(label, coeff)` or sparse `(letters, qubits, coeff)`: `("ZZ", [1, 2],
    /// 1.0)` is Z on qubits 1 and 2 at any session width.
    fn expectation(&mut self, terms: Vec<PyTerm>) -> PyResult<f64> {
        let terms = dense_terms(self.inner.num_qubits(), terms)?;
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
        self.inner.expectation_labels(&refs).map_err(value_error)
    }

    /// One exact value per term, `coeff · ⟨ψ|P|ψ⟩` (`Tr(ρP)` on a density matrix), in
    /// term order: `expectation` of each term alone, so they sum to `expectation(terms)`
    /// up to rounding. An empty list gives an empty list.
    fn expectation_values(&mut self, terms: Vec<PyTerm>) -> PyResult<Vec<f64>> {
        let terms = dense_terms(self.inner.num_qubits(), terms)?;
        terms
            .iter()
            .map(|(label, coeff)| {
                self.inner
                    .expectation_labels(&[(label.as_str(), *coeff)])
                    .map_err(value_error)
            })
            .collect()
    }

    /// Draws `shots` basis-state indices, shape `(shots,)`, without collapsing the state.
    ///
    /// Signed (`int64`) so the result works directly with `np.bincount` and indexing.
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let indices = self.inner.sample(shots).map_err(value_error)?;
        let signed = indices
            .into_iter()
            .map(|i| i64::try_from(i).map_err(value_error))
            .collect::<PyResult<Vec<i64>>>()?;
        Ok(signed.into_pyarray(py))
    }
}

#[pymodule]
fn qcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCircuit>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyNoiseModel>()?;
    m.add_class::<PyParam>()?;
    m.add_class::<PyLoopVar>()?;
    m.add_class::<PyExpr>()?;
    m.add_class::<PyVar>()?;
    m.add_class::<PyOptimizeResult>()?;
    m.add_class::<PyRequest>()?;
    m.add_class::<PyEvaluation>()?;
    m.add_class::<PyExactCost>()?;
    m.add_class::<PyShotCost>()?;
    m.add_class::<PyAmplitudeEstimate>()?;
    m.add_function(wrap_pyfunction!(statevector, m)?)?;
    m.add_function(wrap_pyfunction!(density_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(outcome_average, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_mps, m)?)?;
    m.add_function(wrap_pyfunction!(run_auto, m)?)?;
    m.add_function(wrap_pyfunction!(expectation, m)?)?;
    m.add_function(wrap_pyfunction!(pauli_propagation, m)?)?;
    m.add_function(wrap_pyfunction!(estimate, m)?)?;
    m.add_function(wrap_pyfunction!(gradient, m)?)?;
    m.add_function(wrap_pyfunction!(parameter_shift, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)?;
    m.add_function(wrap_pyfunction!(parameter_shift_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(metric_tensor, m)?)?;
    m.add_function(wrap_pyfunction!(natural_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(metric_evaluation, m)?)?;
    m.add_function(wrap_pyfunction!(minimize, m)?)?;
    m.add_function(wrap_pyfunction!(exact_cost, m)?)?;
    m.add_function(wrap_pyfunction!(shot_cost, m)?)?;
    m.add_function(wrap_pyfunction!(fidelity, m)?)?;
    m.add_function(wrap_pyfunction!(trotter, m)?)?;
    m.add_function(wrap_pyfunction!(controlled, m)?)?;
    m.add_function(wrap_pyfunction!(phase_estimation, m)?)?;
    m.add_function(wrap_pyfunction!(phase_estimation_powers, m)?)?;
    m.add_function(wrap_pyfunction!(iterative_phase_estimation, m)?)?;
    m.add_function(wrap_pyfunction!(iterative_phase_estimation_from, m)?)?;
    m.add_function(wrap_pyfunction!(phase_from_bits, m)?)?;
    m.add_function(wrap_pyfunction!(simon, m)?)?;
    m.add_function(wrap_pyfunction!(simon_recover, m)?)?;
    m.add_function(wrap_pyfunction!(good_state_oracle, m)?)?;
    m.add_function(wrap_pyfunction!(grover_operator, m)?)?;
    m.add_function(wrap_pyfunction!(grover_power, m)?)?;
    m.add_function(wrap_pyfunction!(amplitude_estimation, m)?)?;
    m.add_function(wrap_pyfunction!(amplitude_from_bits, m)?)?;
    m.add_function(wrap_pyfunction!(mlae, m)?)?;
    m.add_function(wrap_pyfunction!(default_evaluation_qubits, m)?)?;
    m.add_function(wrap_pyfunction!(modular_multiplier, m)?)?;
    m.add_function(wrap_pyfunction!(order_finding, m)?)?;
    m.add_function(wrap_pyfunction!(iterative_order_finding, m)?)?;
    m.add_function(wrap_pyfunction!(order_from_bits, m)?)?;
    m.add_function(wrap_pyfunction!(factors_from_order, m)?)?;
    m.add_function(wrap_pyfunction!(qaoa_maxcut, m)?)?;
    m.add_function(wrap_pyfunction!(maxcut_observable, m)?)?;
    m.add_function(wrap_pyfunction!(from_qasm3, m)?)?;
    Ok(())
}
