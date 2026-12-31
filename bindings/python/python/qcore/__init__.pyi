"""Type stubs for the `qcore` extension module (built from `src/lib.rs`).

Keep in step with `src/lib.rs`: `tests/test_qcore.py` checks that every public name,
method and parameter here exists at runtime and the other way round. Public docstrings
are generated from the runtime `__doc__`, so edit them only in `src/lib.rs` and run
`tools/sync_stub_docs.py` (a test fails when they are stale).
"""

from typing import Callable, Literal, Optional, Sequence, Union, final

import numpy as np
from numpy.typing import NDArray

_Angle = Union[float, "Param", "LoopVar"]
"""A rotation angle: a number, a `Param` bound later with `Circuit.bind`, or a `LoopVar`
bound by each iteration of a `for` loop."""

_Operand = Union["Expr", bool, int, float]
"""An operand of a classical expression: an `Expr` or `Var`, a `bool`, a non-negative
`int` (a `uint` literal), or a `float` (a `float[64]` literal)."""

_Condition = Union[tuple[int, Union[bool, int]], tuple[Sequence[int], int], "Expr"]
"""A condition: `(clbit, value)`, `(clbits, value)` or a `bool` `Expr`."""

_PauliTerms = list[Union[tuple[str, float], tuple[str, Sequence[int], float]]]
"""An observable as a list of terms, each a dense `(label, coefficient)` pair (the rightmost
label character is qubit 0) or a sparse `(letters, qubits, coefficient)` triple whose `k`-th
letter acts on `qubits[k]`, as Qiskit's `SparsePauliOp.from_sparse_list`: `("XZ", [1, 4],
1.0)` is X on qubit 1 and Z on qubit 4. Sparse terms need as many letters as qubits and
distinct non-negative qubits below the width (Qiskit zips the two and accepts negative
indices); `("", [], c)` is `c` times the identity. Both forms may be mixed."""

_DensePauliTerms = list[tuple[str, float]]
"""An observable as dense `(label, coefficient)` pairs; the rightmost character is qubit 0."""

_Edge = tuple[int, int, float]
"""A weighted graph edge `(i, j, w)`."""

_TruncationReport = dict[str, Union[float, int]]
"""MPS truncation: `discarded_weight`, `fidelity_lower_bound` (floats), `max_bond`,
`truncations` (ints)."""

_PauliPropagation = dict[str, Union[float, int, bool]]
"""A value from Pauli propagation: `value`, `error_bound`, `observable_norm` (floats),
`bound_is_informative` (bool), `dropped_terms`, `peak_terms`, `rotations` (ints)."""

_Estimate = dict[str, Union[float, int, list[int]]]
"""A shot-based estimate: `value`, `std_error` (floats), `groups`, `shots` (ints),
`group_shots` (list of ints)."""

_Constraint = dict[
    str, Union[str, Callable[[list[float]], Union[float, Sequence[float], NDArray[np.float64]]]]
]
"""A constraint of `minimize(..., method="cobyla")`, as SciPy writes it: `"type"` is
`"ineq"` (`fun(x) >= 0`) or `"eq"` (`fun(x) = 0`), and `"fun"` the function."""

_OptimizerOption = Union[
    float,
    bool,
    str,
    Sequence[tuple[Optional[float], Optional[float]]],
    Sequence[Sequence[float]],
    Callable[[list[float], list[float]], float],
    Sequence[_Constraint],
    None,
]
"""A `minimize` option: a number, `adaptive`, `backtracking` or `return_mean` (bool),
`line_search` (str), `bounds` (`(lower, upper)` pairs, `None` for an open side),
`initial_simplex` (vertices), `fidelity` (a callable `fidelity(x, y)`), `constraints` (dictionaries) or
`None` for a default (`max_cg_iterations`, `shot_budget`, CMA-ES's `population` and
`max_evaluations`)."""

@final
class Param:
    """A circuit parameter: the angle `coeff × values[index]` once bound."""

    @property
    def index(self) -> int:
        """The parameter's position in the `values` list given to `Circuit.bind`."""
    @property
    def coeff(self) -> float:
        """The factor that multiplies the bound value."""
    def __new__(cls, index: int, coeff: float = 1.0) -> Param: ...
    def __mul__(self, k: float) -> Param: ...
    def __rmul__(self, k: float) -> Param: ...
    def __neg__(self) -> Param: ...

@final
class LoopVar:
    """A `for` loop's value in a gate angle: `offset + coeff × v`, `v` the current value of
    the loop `up` levels out from the gate (0 the innermost loop; `while` loops do not
    count). Build it like a `Param` (`0.1 + 0.3 * qcore.LoopVar()`) and give it to a
    gate in a loop body (`Circuit.loop_body`); the circuit that holds the loop refuses
    it with `ValueError` when no loop is that far out. Each iteration binds it to a
    number when the gate runs (one multiply, one add), so a run is the unrolled circuit.
    A sum of a loop variable and a `Param` is two gates (`rx(p)` then `rx(LoopVar())`)."""

    @property
    def up(self) -> int:
        """How many `for` loops out the loop is (0 the innermost)."""
    @property
    def coeff(self) -> float:
        """The factor that multiplies the loop value."""
    @property
    def offset(self) -> float:
        """The constant added to the product."""
    def __new__(cls, up: int = 0, coeff: float = 1.0, offset: float = 0.0) -> LoopVar: ...
    def __mul__(self, k: float) -> LoopVar: ...
    def __rmul__(self, k: float) -> LoopVar: ...
    def __add__(self, k: float) -> LoopVar: ...
    def __radd__(self, k: float) -> LoopVar: ...
    def __sub__(self, k: float) -> LoopVar: ...
    def __rsub__(self, k: float) -> LoopVar: ...
    def __neg__(self) -> LoopVar: ...

class Expr:
    """A classical expression over clbits, registers, variables, integer and float
    literals, for `Circuit.store` and for `if_else` / `while_loop` conditions and
    `switch` values.

    Build one with the Python operators on a `Var` or another `Expr` (`n + 1`,
    `a & b`, `~a`, `-x`, `a << 1`, `n < 3`, `n == 3`, `u[k]` for bit `k` of a `uint`;
    `/` and `//` both divide: IEEE division on floats, integer division on `uint`s) or
    with the Qiskit-named constructors, reached as `qcore.expr` (`expr.add(n, 1)`,
    `expr.logic_and(a, b)`, `expr.equal(n, 3)`). An `int` in an expression is a literal
    of the narrowest `uint` that holds it and a `float` a `float[64]` literal (a float
    and a `uint` do not mix without `expr.cast`); a clbit is `expr.clbit(i)` and a
    register `expr.register([i, j])`. Types are checked when the expression reaches the circuit
    (`store`, `if_else`, `while_loop`, `switch`), which raises `ValueError` for what
    Qiskit refuses. Every comparison, `==` and `!=` included, builds an expression, so an
    `Expr` has no truth value and no hash: `and`, `or`, `not`, `if`, `in` and chained
    comparisons raise `TypeError`; use `expr.logic_and`, `expr.logic_or` and
    `expr.logic_not`. Compare two expressions structurally with `repr`."""

    @staticmethod
    def lift(value: _Operand, ty: Optional[str] = None) -> Expr:
        """Lifts a `Var`, `Expr`, `bool` or non-negative `int` to an expression. An `int` is a
        literal of the narrowest `uint` that holds it, or of the width in `ty`
        (`"uint[n]"`, which must hold the value); `ty` may also be `"bool"` for a `bool`."""
    @staticmethod
    def clbit(index: int) -> Expr:
        """The `bool` read of clbit `index`."""
    @staticmethod
    def register(clbits: Sequence[int]) -> Expr:
        """The `uint` read of the register `clbits` (1 to 64 distinct clbits; bit `k` of the
        value is `clbits[k]`)."""
    @staticmethod
    def cast(operand: _Operand, ty: str) -> Expr:
        """Converts to `ty` (`"bool"`, `"uint[n]"` or `"float"`): `uint` to `bool` is
        "non-zero", `bool` to `uint` is 0 or 1, and a narrower `uint` keeps the low bits;
        a float to `bool` is "not 0.0" (NaN is true), a float to `uint[n]` truncates
        toward zero and fails the run with `ValueError` for NaN or a value that does not
        fit, and a `bool` or `uint` to `"float"` rounds to the nearest float."""
    @staticmethod
    def bit_and(a: _Operand, b: _Operand) -> Expr:
        """Bitwise and: two `bool`s or two `uint`s."""
    @staticmethod
    def bit_or(a: _Operand, b: _Operand) -> Expr:
        """Bitwise or: two `bool`s or two `uint`s."""
    @staticmethod
    def bit_xor(a: _Operand, b: _Operand) -> Expr:
        """Bitwise exclusive or: two `bool`s or two `uint`s."""
    @staticmethod
    def logic_and(a: _Operand, b: _Operand) -> Expr:
        """Logical and, a `bool`; a `uint` operand counts as non-zero. Stops at a false left
        operand."""
    @staticmethod
    def logic_or(a: _Operand, b: _Operand) -> Expr:
        """Logical or, a `bool`; a `uint` operand counts as non-zero. Stops at a true left
        operand."""
    @staticmethod
    def equal(a: _Operand, b: _Operand) -> Expr:
        """Equality of two `bool`s or two `uint`s, a `bool`."""
    @staticmethod
    def not_equal(a: _Operand, b: _Operand) -> Expr:
        """Inequality of two `bool`s or two `uint`s, a `bool`."""
    @staticmethod
    def less(a: _Operand, b: _Operand) -> Expr:
        """`a < b` on two `uint`s (unsigned), a `bool`."""
    @staticmethod
    def less_equal(a: _Operand, b: _Operand) -> Expr:
        """`a <= b` on two `uint`s (unsigned), a `bool`."""
    @staticmethod
    def greater(a: _Operand, b: _Operand) -> Expr:
        """`a > b` on two `uint`s (unsigned), a `bool`."""
    @staticmethod
    def greater_equal(a: _Operand, b: _Operand) -> Expr:
        """`a >= b` on two `uint`s (unsigned), a `bool`."""
    @staticmethod
    def shift_left(a: _Operand, b: _Operand) -> Expr:
        """`a << b`: keeps the type of `a`, wraps modulo `2**n`, and a shift by `n` bits or
        more gives 0."""
    @staticmethod
    def shift_right(a: _Operand, b: _Operand) -> Expr:
        """`a >> b`: logical, keeps the type of `a`, and a shift by `n` bits or more gives 0."""
    @staticmethod
    def add(a: _Operand, b: _Operand) -> Expr:
        """`a + b` on two `uint`s, wrapping modulo `2**n` of the wider operand."""
    @staticmethod
    def sub(a: _Operand, b: _Operand) -> Expr:
        """`a - b` on two `uint`s, wrapping modulo `2**n` of the wider operand."""
    @staticmethod
    def mul(a: _Operand, b: _Operand) -> Expr:
        """`a * b` on two `uint`s, wrapping modulo `2**n` of the wider operand."""
    @staticmethod
    def div(a: _Operand, b: _Operand) -> Expr:
        """`a // b` on two `uint`s, rounding toward zero; a zero divisor fails the run with
        `ValueError`."""
    @staticmethod
    def bit_not(operand: _Operand) -> Expr:
        """Bitwise not of a `bool` or a `uint` (a `uint` flips its `n` bits)."""
    @staticmethod
    def logic_not(operand: _Operand) -> Expr:
        """Logical not, a `bool`; a `uint` operand counts as non-zero."""
    @staticmethod
    def negate(operand: _Operand) -> Expr:
        """`-x` of a float (a `bool` or `uint` cannot be negated)."""
    @staticmethod
    def index(target: _Operand, index: _Operand) -> Expr:
        """Bit `index` (0 the least significant) of the `uint` `target`, a `bool`; `index` is
        a `uint` expression. A literal index past the width is refused when the
        expression reaches the circuit, a computed one fails the run with `ValueError`.
        `target[index]` is the same. Bit `index` of a `Var` is also a store target."""
    def __and__(self, other: _Operand) -> Expr: ...
    def __rand__(self, other: _Operand) -> Expr: ...
    def __or__(self, other: _Operand) -> Expr: ...
    def __ror__(self, other: _Operand) -> Expr: ...
    def __xor__(self, other: _Operand) -> Expr: ...
    def __rxor__(self, other: _Operand) -> Expr: ...
    def __lshift__(self, other: _Operand) -> Expr: ...
    def __rlshift__(self, other: _Operand) -> Expr: ...
    def __rshift__(self, other: _Operand) -> Expr: ...
    def __rrshift__(self, other: _Operand) -> Expr: ...
    def __add__(self, other: _Operand) -> Expr: ...
    def __radd__(self, other: _Operand) -> Expr: ...
    def __sub__(self, other: _Operand) -> Expr: ...
    def __rsub__(self, other: _Operand) -> Expr: ...
    def __mul__(self, other: _Operand) -> Expr: ...
    def __rmul__(self, other: _Operand) -> Expr: ...
    def __floordiv__(self, other: _Operand) -> Expr: ...
    def __rfloordiv__(self, other: _Operand) -> Expr: ...
    def __truediv__(self, other: _Operand) -> Expr: ...
    def __rtruediv__(self, other: _Operand) -> Expr: ...
    def __invert__(self) -> Expr: ...
    def __neg__(self) -> Expr: ...
    def __getitem__(self, index: _Operand) -> Expr: ...
    def __iter__(self) -> None: ...
    def __lt__(self, other: _Operand) -> Expr: ...
    def __le__(self, other: _Operand) -> Expr: ...
    def __gt__(self, other: _Operand) -> Expr: ...
    def __ge__(self, other: _Operand) -> Expr: ...
    def __eq__(self, other: _Operand) -> Expr: ...  # type: ignore[override]
    def __ne__(self, other: _Operand) -> Expr: ...  # type: ignore[override]
    def __bool__(self) -> bool: ...

@final
class Var(Expr):
    """A classical variable declared by `Circuit.var`: an `Expr` that reads it, and the
    target `Circuit.store` writes (`v[k]` writes bit `k` of a `uint` one). `name`, `ty`
    (`"bool"`, `"uint[n]"` or `"float[64]"`) and `init` (the value it holds when every run
    starts) describe the declaration."""

    @property
    def name(self) -> str:
        """The variable's name."""
    @property
    def ty(self) -> str:
        """The variable's type, `"bool"`, `"uint[n]"` or `"float[64]"`."""
    @property
    def init(self) -> Union[int, float]:
        """The value the variable holds when a run starts: an `int` (0 or 1 for a `bool`),
        or a `float` for a float variable."""

expr = Expr
"""`qcore.expr` is the `Expr` class: its static methods are the Qiskit-named constructors
(`expr.add(n, 1)`, `expr.equal(n, 3)`)."""

@final
class OptimizeResult:
    """The outcome of `minimize`: `x` (a NumPy array), `value`, `iterations`,
    `evaluations`, `converged`, `reason`, `history`, `shots`, `history_shots` and
    `max_violation`."""

    @property
    def x(self) -> NDArray[np.float64]:
        """The final parameters, as a one-dimensional `float64` array."""
    @property
    def value(self) -> float:
        """The cost at `x`."""
    @property
    def iterations(self) -> int:
        """Steps taken; for CMA-ES, generations."""
    @property
    def evaluations(self) -> int:
        """Calls of the cost function."""
    @property
    def converged(self) -> bool:
        """`True` when the run stopped on a tolerance (never for SPSA). A converged COBYLA
        result violates no constraint by more than `feasibility_tolerance`."""
    @property
    def reason(
        self,
    ) -> Literal[
        "gradient_tolerance",
        "value_tolerance",
        "max_iterations",
        "simplex_tolerance",
        "max_evaluations",
        "step_tolerance",
        "shot_budget",
        "radius_tolerance",
        "infeasible",
        "rounding_errors",
        "diverged",
    ]:
        """`"gradient_tolerance"`, `"value_tolerance"`, `"max_iterations"`, for
        Nelder–Mead, L-BFGS-B, COBYLA and CMA-ES `"max_evaluations"`, for Nelder–Mead
        `"simplex_tolerance"`, for Newton-CG and CMA-ES `"step_tolerance"`, for iCANS and
        QNG `"shot_budget"`, for COBYLA `"radius_tolerance"` (the trust region reached
        `final_radius`) or `"infeasible"` (it did, but no evaluated point is within
        `feasibility_tolerance`), for COBYLA and CMA-ES `"rounding_errors"`, or for CMA-ES
        `"diverged"` (the steps grew to `1e4` times `initial_step`)."""
    @property
    def history(self) -> list[tuple[int, float, Optional[float]]]:
        """One `(iteration, value, gradient_norm)` per iteration, the start included;
        `gradient_norm` is the max-norm of the gradient, `None` for SPSA, Nelder–Mead,
        COBYLA and CMA-ES. For CMA-ES `value` is the best cost of each generation."""
    @property
    def shots(self) -> Optional[int]:
        """The shots every call of `fun` reported in its `Evaluation`, summed; `None` when
        one call reported none (every tuple-returning `fun`)."""
    @property
    def history_shots(self) -> list[Optional[int]]:
        """The running shot total at each `history` entry, as `shots` counts it."""
    @property
    def max_violation(self) -> Optional[float]:
        """The greatest violation of a constraint or bound at `x` (0 when all hold) for
        `method="cobyla"`, `None` for every other method."""

@final
class Request:
    """What one call of a cost asks for, as `minimize(..., pass_request=True)` passes it
    to `fun(x, request)`: `gradient`, `metric` and `hessian` (bools; the value is always
    wanted), `value_shots` (shots for the value estimate) and `gradient_shots` (shots per
    gradient component), `None` for the cost's own default. With `metric=True`,
    `metric_approx` (`"full"`, `"block"` or `"diag"`) is the part of the metric wanted and
    `metric_shots` the shots per metric circuit.

    A cost may return more than it was asked for; the optimizers then use what came
    back. `Request()` asks for the value alone; the constructor takes the same names as
    keywords, for calling a cost such as `shot_cost`'s directly."""

    def __new__(
        cls,
        gradient: bool = False,
        metric: bool = False,
        hessian: bool = False,
        value_shots: Optional[int] = None,
        gradient_shots: Optional[Sequence[int]] = None,
        metric_approx: Literal["full", "block", "diag"] = "full",
        metric_shots: Optional[int] = None,
    ) -> Request: ...
    @property
    def gradient(self) -> bool:
        """Whether the gradient is wanted."""
    @property
    def metric(self) -> bool:
        """Whether the metric tensor is wanted."""
    @property
    def hessian(self) -> bool:
        """Whether the Hessian is wanted."""
    @property
    def value_shots(self) -> Optional[int]:
        """Shots for the value estimate, or `None` for the cost's default."""
    @property
    def gradient_shots(self) -> Optional[list[int]]:
        """Shots per gradient component, or `None` for the cost's default."""
    @property
    def metric_approx(self) -> Literal["full", "block", "diag"]:
        """The part of the metric wanted: `"full"`, `"block"` or `"diag"`."""
    @property
    def metric_shots(self) -> Optional[int]:
        """Shots per metric circuit, or `None` for the cost's default."""

@final
class Evaluation:
    """What one call of a cost returns: `value`, and when computed `gradient`, `metric` and
    `hessian` (`(P, P)` arrays), `shots` (the shots the call ran) and the standard errors
    `value_std_error` and `gradient_std_errors`.

    `fun` may return one in place of a tuple for every `minimize` method. `"icans"` reads
    `gradient_std_errors`; `OptimizeResult.shots` sums `shots` when every call reports
    them. A `metric` or `hessian` that is not a square matrix is a `ValueError`."""

    def __new__(
        cls,
        value: float,
        gradient: Optional[Sequence[float]] = None,
        metric: Optional[Union[NDArray[np.float64], Sequence[Sequence[float]]]] = None,
        hessian: Optional[Union[NDArray[np.float64], Sequence[Sequence[float]]]] = None,
        shots: Optional[int] = None,
        value_std_error: Optional[float] = None,
        gradient_std_errors: Optional[Sequence[float]] = None,
    ) -> Evaluation: ...
    @property
    def value(self) -> float:
        """The cost's value."""
    @property
    def gradient(self) -> Optional[list[float]]:
        """The gradient, or `None`."""
    @property
    def metric(self) -> Optional[NDArray[np.float64]]:
        """The metric tensor as a `(P, P)` `float64` array, or `None`."""
    @property
    def hessian(self) -> Optional[NDArray[np.float64]]:
        """The Hessian as a `(P, P)` `float64` array, or `None`."""
    @property
    def shots(self) -> Optional[int]:
        """The shots the call ran, or `None`."""
    @property
    def value_std_error(self) -> Optional[float]:
        """The value's standard error, or `None`."""
    @property
    def gradient_std_errors(self) -> Optional[list[float]]:
        """Each gradient component's standard error, or `None`."""

@final
class ExactCost:
    """The exact cost of `exact_cost`: called as `cost(x, request)`, it returns an
    `Evaluation` with the value and only the requested gradient, metric and Hessian."""

    def __call__(self, x: Sequence[float], request: Request) -> Evaluation: ...

@final
class ShotCost:
    """The shot-based cost of `shot_cost`: called as `cost(x, request)`, it returns an
    `Evaluation` with the estimated value, the requested gradient, the shots spent and
    the standard errors. Each call advances its own seed stream."""

    def __call__(self, x: Sequence[float], request: Request) -> Evaluation: ...

@final
class AmplitudeEstimate:
    """The outcome of `mlae`: `theta`, `amplitude` and `std_error`."""

    @property
    def theta(self) -> float:
        """The angle `theta` in `[0, pi/2]` with `amplitude = sin(theta)**2`."""
    @property
    def amplitude(self) -> float:
        """The amplitude estimate `sin(theta)**2`."""
    @property
    def std_error(self) -> float:
        """Cramer-Rao bound on the amplitude's standard error; 0 at amplitude 0 or 1."""

@final
class Circuit:
    """A quantum circuit on `num_qubits` qubits and `num_clbits` classical bits."""

    def __new__(cls, num_qubits: int, num_clbits: int = 0) -> Circuit: ...
    @staticmethod
    def loop_body(num_qubits: int, num_clbits: int = 0) -> Circuit:
        """An empty circuit meant as the body of a `while_loop` or `for_loop`: its top level
        counts as inside a loop, so `break_loop` and `continue_loop` are accepted there.
        Running it on its own with a top-level jump raises `ValueError`."""
    def body(self, loop_body: bool = False) -> Circuit:
        """An empty circuit with this circuit's qubit and clbit counts and variables, to
        build a block body (`if_else`, `while_loop`, `switch`) that reads or stores
        variables. With `loop_body=True` it is also a `Circuit.loop_body`."""
    def var(self, name: str, ty: str, init: Union[int, float, None] = None) -> Var:
        """Declares a classical variable of type `ty` (`"bool"`, `"uint[n]"` with n from 1 to
        64, or `"float"`, a 64-bit IEEE float) that holds `init` when every run (and every
        `Session.apply`, unless the session shares it: `Session.share`) starts, and
        returns it. `init` is an `int` for a `bool` or `uint` and any number but NaN for a
        float. Names are distinct, and a variable belongs to the whole circuit.
        Declare it before building the ops that use it; bodies take it from
        `Circuit.body()`."""
    @property
    def vars(self) -> list[Var]:
        """The declared variables, in declaration order."""
    def store(self, target: Union[Var, Expr, int, Sequence[int]], value: _Operand) -> None:
        """Evaluates `value` (an `Expr`, `Var`, `bool`, `int` or `float`) and writes it to
        `target`: a `Var`, bit `v[k]` of a `uint` `Var` (a `bool` value; the other bits
        stay), a clbit index (a `bool` value; a classical write, so no readout error
        applies to it) or a list of clbits (a `uint` value's low bits, bit `k` into
        `target[k]`). The value's type must fit the target's without a cast."""
    @property
    def is_loop_body(self) -> bool:
        """True for a circuit made with `Circuit.loop_body`."""
    @property
    def num_qubits(self) -> int:
        """The number of qubits."""
    @property
    def num_clbits(self) -> int:
        """The number of classical bits."""
    @property
    def num_params(self) -> int:
        """The number of parameters: one more than the largest `Param` index used, or 0
        for a fully numeric circuit."""
    def __len__(self) -> int: ...
    def id(self, q: int) -> None:
        """The identity on qubit `q`: it changes no state, but a noise rule naming `"id"` adds
        its errors there (the idle-noise hook)."""
    def x(self, q: int) -> None:
        """Pauli X (bit flip) on qubit `q`."""
    def y(self, q: int) -> None:
        """Pauli Y on qubit `q`."""
    def z(self, q: int) -> None:
        """Pauli Z (phase flip) on qubit `q`."""
    def h(self, q: int) -> None:
        """Hadamard on qubit `q`."""
    def s(self, q: int) -> None:
        """S gate, `diag(1, i)`, on qubit `q`."""
    def sdg(self, q: int) -> None:
        """Inverse of `s`, `diag(1, -i)`, on qubit `q`."""
    def t(self, q: int) -> None:
        """T gate, `diag(1, e^{iπ/4})`, on qubit `q`."""
    def tdg(self, q: int) -> None:
        """Inverse of `t`, `diag(1, e^{-iπ/4})`, on qubit `q`."""
    def rx(self, theta: _Angle, q: int) -> None:
        """Rotation `exp(-iθX/2)` by `theta` (a number or a `Param`) on qubit `q`."""
    def ry(self, theta: _Angle, q: int) -> None:
        """Rotation `exp(-iθY/2)` by `theta` (a number or a `Param`) on qubit `q`."""
    def rz(self, theta: _Angle, q: int) -> None:
        """Rotation `Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})` by `theta` (a number or a `Param`)
        on qubit `q`."""
    def p(self, lam: _Angle, q: int) -> None:
        """Phase gate `diag(1, e^{iλ})` with angle `lam` (a number or a `Param`) on qubit `q`."""
    def cx(self, control: int, target: int) -> None:
        """Controlled-X (CNOT) with `control` and `target` qubits."""
    def cz(self, a: int, b: int) -> None:
        """Controlled-Z on qubits `a` and `b` (symmetric)."""
    def swap(self, a: int, b: int) -> None:
        """Swaps qubits `a` and `b`."""
    def rzz(self, theta: _Angle, a: int, b: int) -> None:
        """Two-qubit rotation `exp(-iθ Z⊗Z/2)` by `theta` (a number or a `Param`) on qubits
        `a` and `b`."""
    def cp(self, lam: _Angle, a: int, b: int) -> None:
        """Controlled phase: multiplies the `|11⟩` amplitude of qubits `a` and `b` by `e^{iλ}`,
        with `lam` a number or a `Param`."""
    def mcz(self, qubits: list[int]) -> None:
        """Multi-controlled Z: flips the sign of the amplitudes where every qubit in
        `qubits` is 1."""
    def measure(self, qubit: int, clbit: int) -> None:
        """Measures `qubit` into classical bit `clbit`."""
    def measure_all(self) -> None:
        """Measures every qubit `i` into classical bit `i`; the circuit needs at least as many
        classical bits as qubits."""
    def reset(self, q: int) -> None:
        """Resets qubit `q` to |0⟩ (a mid-circuit operation, not a unitary)."""
    def delay(self, duration: float, q: int, unit: str = "dt") -> None:
        """Waits `duration` in `unit` (`"dt"`, `"ns"`, `"us"`, `"ms"` or `"s"`; an integer for
        `"dt"`) on qubit `q`, as Qiskit's `delay`: the identity unless a noise model
        attaches errors to `"delay"` or relaxation over its duration."""
    def if_else(
        self,
        condition: _Condition,
        then_body: Circuit,
        else_body: Optional[Circuit] = None,
    ) -> None:
        """Runs `then_body` when `condition` holds on the classical bits at this point, else
        `else_body` (if given). `condition` is `(clbit, value)` with `value` a bool (or 0
        or 1), or `(clbits, value)` with an int whose bit `k` is compared with
        `clbits[k]`, as Qiskit's `if_test`, or a `bool` `Expr` over clbits and variables
        (`n < 3`, `expr.logic_and(a, b)`). The bodies are circuits with this circuit's
        qubit and clbit counts (build one that uses variables with `Circuit.body()`);
        their `Param`s share this circuit's indices, and they may measure and hold further
        blocks. A clbit never measured reads 0. In a circuit with blocks, readout errors
        act when each bit is measured, so a condition reads the bit as read."""
    def while_loop(
        self,
        condition: _Condition,
        body: Circuit,
    ) -> None:
        """Runs `body` while `condition` holds on the classical bits, checking it before
        every iteration. `condition` is as in `if_else`; `body` has this circuit's qubit
        and clbit counts and may hold `break_loop` and `continue_loop` (build it with
        `Circuit.loop_body`). A run raises `ValueError` if one loop entry exceeds the
        simulator's iteration limit."""
    def for_loop(
        self,
        range: Union[range, tuple[int, int, int]],
        body: Circuit,
    ) -> None:
        """Runs `body` once per value of `range` (a Python `range` or a `(start, stop, step)`
        tuple). A gate angle in `body` reads the loop's value through `qcore.LoopVar`
        (`body.ry(0.1 + 0.3 * qcore.LoopVar(), 0)`). `body` has this circuit's qubit and
        clbit counts and may hold `break_loop` and `continue_loop` (build it with
        `Circuit.loop_body`)."""
    def switch(
        self,
        clbits: Union[Sequence[int], Expr],
        cases: Sequence[tuple[Sequence[int], Circuit]],
        default: Optional[Circuit] = None,
    ) -> None:
        """Reads the register `clbits` (a list; bit `k` of the value is `clbits[k]`) or an
        `Expr` (a `bool`, 0 or 1, or a `uint`) and runs the first `(values, body)` in
        `cases` whose `values` list contains that value, else `default` (if given). Every
        body has this circuit's qubit and clbit counts (and, for variables,
        `Circuit.body()`)."""
    def break_loop(self) -> None:
        """Leaves the innermost enclosing `while_loop` or `for_loop`. Valid only inside a
        circuit built with `Circuit.loop_body` (otherwise raises `ValueError`)."""
    def continue_loop(self) -> None:
        """Ends the current iteration of the innermost enclosing `while_loop` or `for_loop`.
        Valid only inside a circuit built with `Circuit.loop_body` (otherwise raises
        `ValueError`)."""
    def bind(self, values: list[float]) -> Circuit:
        """A new circuit with every `Param(i)` replaced by `values[i]`."""
    def to_qasm3(self) -> str:
        """OpenQASM 3 text (`stdgates.inc` names, registers `q` and `c`)."""

@final
class NoiseModel:
    """Gate and readout errors for `run(..., noise=model)` and `Session(..., noise=model)`.

    Every `add_*` call adds an error, as Aer's `add_all_qubit_quantum_error` /
    `add_quantum_error`: without `gates` to every unitary gate with as many qubits as the
    error (`cx`, `cz`, `swap`, `cp` for two; `mcphase`, a multi-controlled phase, for
    three or more), with `gates` (Aer's names, e.g. `["h", "rz"]`, plus `"measure"`,
    `"reset"` and `"delay"`) to those, and with `qubits` only where the op acts on exactly
    those qubits, in order. A `delay` takes errors only when named, and thermal
    relaxation over its duration from `add_delay_relaxation`. Errors on the same op compose in call order; errors with `qubits`
    replace, on those qubits, the errors without. An error on `measure` acts before the
    measurement. Ideal errors are ignored, as in Aer. Labels follow Qiskit: the rightmost
    character acts on the gate's first qubit. A readout error flips measured bits, on
    every qubit or on the qubits given."""

    def __new__(cls) -> NoiseModel: ...
    def add_depolarizing(
        self,
        p: float,
        num_qubits: int = 1,
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """Depolarizing error with probability `p` (Qiskit's convention) on `num_qubits`
        (1 to 8) qubits, after every gate of that size or the `gates` / `qubits` named."""
    def add_pauli(
        self,
        terms: list[tuple[str, float]],
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """Pauli error from `[(label, probability), ...]` (e.g. `[("X", 0.01), ("Z", 0.02)]`)
        after every gate on as many qubits as the labels have characters, or after the
        `gates` / `qubits` a rule names."""
    def add_amplitude_damping(
        self, gamma: float, gates: Optional[list[str]] = None, qubits: Optional[list[int]] = None
    ) -> None:
        """Amplitude damping (T1 decay) with probability `gamma` after every one-qubit gate,
        or after the `gates` / `qubits` a rule names."""
    def add_phase_damping(
        self, lam: float, gates: Optional[list[str]] = None, qubits: Optional[list[int]] = None
    ) -> None:
        """Phase damping (pure dephasing) with parameter `lam` after every one-qubit gate, or
        after the `gates` / `qubits` a rule names."""
    def add_thermal_relaxation(
        self,
        t1: float,
        t2: float,
        time: float,
        excited_state_population: float = 0.0,
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """Thermal relaxation over `time` with times `t1`, `t2` (same unit, `t2 <= 2*t1`)
        towards an excited-state population `excited_state_population`, after every
        one-qubit gate or the `gates` / `qubits` a rule names, as Qiskit's
        `thermal_relaxation_error`."""
    def add_kraus(
        self,
        ops: Sequence[Union[NDArray[np.complex128], Sequence[Sequence[complex]]]],
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """A Kraus channel from its operators: 2×2 for a one-qubit error, 4×4 for a
        two-qubit one (index `x0 + 2*x1`, `x0` the gate's first qubit, as Qiskit's
        `kraus_error`). Without `gates` / `qubits`, a one-qubit channel follows every
        one-qubit gate and a two-qubit channel every two-qubit gate."""
    def add_delay_relaxation(
        self,
        t1: float,
        t2: float,
        excited_state_population: float = 0.0,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """Thermal relaxation after every `delay` on `qubits` (all qubits when `None`) over
        the delay's duration, with `t1`, `t2` in seconds (`t2 <= 2*t1`), as Aer's
        `RelaxationNoisePass` on `Delay` (what `NoiseModel.from_backend` installs). It
        acts after the errors added with `gates=["delay"]`; a later call replaces an
        earlier one on the qubits they share. Delays in `dt` need `set_dt`."""
    def set_dt(self, dt: float) -> None:
        """The duration of one `dt` sample in seconds, for delays measured in `dt`."""
    def add_readout(
        self, p1_given_0: float, p0_given_1: float, qubits: Optional[list[int]] = None
    ) -> None:
        """Readout error: a true 0 is recorded as 1 with `p1_given_0`, a true 1 as 0 with
        `p0_given_1`. Without `qubits` on every qubit (replacing an earlier all-qubit
        error); with `qubits=[q]` on qubit `q` only, replacing the all-qubit error there,
        as Aer's `add_readout_error(e, [q])`. Correlated (multi-qubit) readout errors are
        not supported."""

@final
class Session:
    """A live quantum state driven step by step (for games and interactive programs).

    `apply(circuit)` queues a unitary circuit, or runs a circuit with measurements at
    once and returns its classical bits; `measure` and `reset` collapse the state;
    `probabilities`, `statevector`, `probability`, `expectation`, `expectation_values`
    and `sample` peek without collapsing. The same `seed` and the same calls give the same outcomes.

    Each `apply` gets its own register, which starts all `False`, and its variables
    start at their `init`, unless `share` gave the session a register and variables kept
    across calls: then a later call can branch on an earlier call's outcome or on a
    counter it keeps (`circuit`, `register`, `set_register`, `value`, `set_value`).

    With `noise`, the session is one noisy trajectory: every gate it runs gets the
    model's error, and readout errors flip the bits `measure` and `apply` report (not
    the state). Peeks show the trajectory's current state.

    With `method="mps"` the state is a matrix-product state: sessions of hundreds of
    qubits work while entanglement stays low. `expectation` and `expectation_values` take
    observables of any width (sparse terms save writing full-width labels);
    `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64, and
    `truncation()` reports how far truncation (`max_bond`, `truncation_threshold`, as in
    `run_mps`) moved the state.

    With `method="density_matrix"` (at most 14 qubits) the state is the density matrix
    ρ, the exact average over noisy trajectories: gate errors are channels and draw
    nothing, `measure` draws an outcome and projects ρ, `reset` is a channel, peeks
    show ρ (`expectation` is `Tr(ρO)`), `density_matrix()` returns it, and
    `statevector()` raises `ValueError` (a mixed state has no amplitudes).

    With `method="stabilizer"` (at most 10 000 qubits) the state is a stabilizer
    tableau: `apply` raises `ValueError` for a circuit that is not Clifford (the
    session is unchanged), and `noise` may hold Pauli and readout errors only.
    `probability`, `expectation` and `expectation_values` are exact at any size (sparse
    terms such as `("ZZ", [1, 2], 1.0)` save writing full-width labels);
    `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64. A
    tableau has no global phase, so `statevector()` makes the nonzero amplitude with the
    smallest index real and positive."""

    def __new__(
        cls,
        num_qubits: int,
        seed: int = 0,
        noise: Optional[NoiseModel] = None,
        method: Literal["statevector", "stabilizer", "mps", "density_matrix"] = "statevector",
        max_bond: Optional[int] = None,
        truncation_threshold: Optional[float] = None,
    ) -> Session: ...
    @property
    def num_qubits(self) -> int:
        """The number of qubits."""
    def apply(self, circuit: Circuit, qubits: Optional[list[int]] = None) -> list[bool]:
        """Applies a bound circuit on the session's qubits; returns its classical bits
        (`False` where nothing measured into them).

        With `qubits`, the circuit may be narrower than the session: its qubit `i` acts
        on session qubit `qubits[i]` (distinct, one per circuit qubit), and noise rules
        name session qubits.

        After `share`, the circuit starts from the shared register and variables and
        writes them back when the call succeeds (see `share`); the bits it returns are
        its own clbits, read after the call."""
    def share(self, template: Optional[Circuit] = None, *, clbits: Optional[int] = None) -> None:
        """Gives the session a classical register and variables kept across `apply` calls:
        the clbits and `Circuit.vars` of `template` (its qubits and ops are ignored), or
        `clbits` bits and no variables. The register starts all `False` and each variable
        at its `init`; calling `share` again replaces them.

        From then on, a circuit given to `apply` whose clbits are at most the shared
        register's (its clbit `i` is shared clbit `i`) and whose variables are the first
        shared ones (build it with `circuit()`) starts from their current values, and its
        measurements and stores are written back when the call succeeds; a failed call
        leaves them as they were. A circuit with no clbits and no variables always fits;
        any other raises `ValueError` before anything runs. `measure` and `reset` never
        touch the shared state."""
    def circuit(self) -> Circuit:
        """An empty circuit of the session's width with the shared clbits and variables
        (the template's `Var` objects work in it), to build the next `apply` call;
        without shared state, an empty circuit without clbits."""
    @property
    def register(self) -> list[bool]:
        """The shared register, clbit 0 first; empty without shared state."""
    def set_register(self, bits: Sequence[bool]) -> None:
        """Overwrites the shared register: one bool per shared clbit (`ValueError`
        otherwise)."""
    def value(self, var: Var) -> Union[int, float]:
        """The current value of the shared variable `var` (from the template, `circuit()`
        or a body of either), a `float` for a float variable and an `int` otherwise;
        `ValueError` when the session shares no such variable."""
    def set_value(self, var: Var, value: Union[int, float]) -> None:
        """Sets the shared variable `var` to `value`, which must fit its type: an `int` for a
        `bool` or `uint`, a number for a float (`ValueError` otherwise, and when the
        session shares no such variable)."""
    def measure(self, qubit: int) -> bool:
        """Measures `qubit` (collapses the state); returns the outcome."""
    def reset(self, qubit: int) -> None:
        """Resets `qubit` to |0⟩."""
    def probabilities(self) -> NDArray[np.float64]:
        """Probability of each basis state (qubit 0 = bit 0 of the index), shape
        `(2**num_qubits,)`."""
    def statevector(self) -> NDArray[np.complex128]:
        """The current amplitudes (qubit 0 = bit 0 of the index), shape `(2**num_qubits,)`;
        `ValueError` on a density-matrix session."""
    def density_matrix(self) -> NDArray[np.complex128]:
        """The density matrix as a `(2**n, 2**n)` array: ρ on a density-matrix session,
        |ψ⟩⟨ψ| otherwise. At most 14 qubits."""
    def probability(self, qubit: int) -> float:
        """Probability that measuring `qubit` gives 1."""
    def rotate_if(
        self, rotation: Literal["RX", "RY", "RZ", "P"], controls: Sequence[int], qubit: int, angle: float
    ) -> None:
        """Turns `qubit` by `angle` with `"RX"`, `"RY"`, `"RZ"` or `"P"` only where every qubit
        in `controls` is 1; elsewhere nothing changes. One control gives a controlled
        rotation (`cry` and so on); `"P"` by π on two controls is `ccz`. `ValueError` for an
        unknown rotation, no controls, a qubit listed twice or out of range, or an angle that
        is not finite; the state then stays as it was."""
    def prepare(self, qubits: Sequence[int], weights: Sequence[float]) -> None:
        """Gives `qubits`, which must be in |0⟩, the odds `weights[i] / sum(weights)` for
        outcome `i`, where bit `j` of `i` is `qubits[j]`; weights left out are zero.
        `ValueError` for a qubit in use (as for every refusal here, the odds stay as they
        were, but checking a qubit reads the state, which runs the queued gates), for too
        few qubits for the weights, and for weights that are negative, not finite or all
        zero."""
    def odds(self, qubits: Sequence[int]) -> NDArray[np.float64]:
        """Exact probabilities of the `2**len(qubits)` outcomes on `qubits`, numbered as in
        `prepare`, shape `(2**len(qubits),)`."""
    def correlation(self, a: int, b: int) -> float:
        """Correlation of the outcomes of measuring `a` and `b`: 1 if they always agree, -1
        if they always differ, 0 if one tells nothing about the other or either is
        certain."""
    def entanglement(self, a: int, b: int) -> float:
        """How entangled `a` and `b` are with each other: 0 not at all, 1 fully, as in a Bell
        pair, in any basis (the concurrence of their two-qubit state). Counts only what the
        two share with each other, so each pair of a three-qubit GHZ state gives 0; on a
        mixed session it is what survives the noise."""
    def entanglement_with_rest(self, qubit: int) -> float:
        """How entangled `qubit` is with all the other qubits together: 0 when it stands
        alone, 1 when its own odds are 50 % but the whole is certain. Raises `ValueError` on
        a mixed session."""
    def wave(self, qubits: Sequence[int]) -> tuple[float, float]:
        """`(x, y) = (⟨X…X⟩, ⟨YX…X⟩)` on `qubits`: how the way in which `qubits[0]` is 1
        stands to the way in which it is 0. `hypot(x, y)` is how strongly the two ways
        interfere, from 0 to 1, and the angle is the phase of the 1 way ahead of the 0
        way. For one qubit, `(1 + x) / 2` is the probability of 0 after an `h`."""
    def link(self, a: int, b: int, agreement: float) -> None:
        """Links `b`, which must be in |0⟩, to `a`: measuring both gives the same outcome
        with probability `agreement` in [0, 1], whatever the odds of `a`, which stay. 1
        links them fully, 0 makes them always differ, 0.5 leaves them unlinked."""
    def fade(self, qubit: int, amount: float) -> None:
        """Depolarizes `qubit` by `amount` in [0, 1]: its odds move towards 50 % and its
        links weaken, and 1 forgets it. Takes no draw. Needs `method="density_matrix"`."""
    def fork(self, seed: int) -> Session:
        """A copy whose later draws come from a generator of its own, started at `seed`, to
        look ahead with; nothing done to one affects the other."""
    def save(self) -> bytes:
        """The state and the generator as bytes, for `Session.restore`: from this call on,
        both give the same outcomes for the same calls. The bytes also load in the C,
        WebAssembly and Godot bindings. `ValueError` for a session with noise, shared
        state, or the MPS or stabilizer method."""
    @staticmethod
    def restore(data: bytes) -> Session:
        """A session continued from the bytes of `save`, on the state-vector or
        density-matrix method that wrote them, without noise. `ValueError` for bytes that
        are not a save or are damaged."""
    def expectation(self, terms: _PauliTerms) -> float:
        """Exact `⟨ψ|O|ψ⟩` (`Tr(ρO)` on a density matrix) with `O = Σ coeff · Pauli`, the
        terms dense `(label, coeff)` or sparse `(letters, qubits, coeff)`: `("ZZ", [1, 2],
        1.0)` is Z on qubits 1 and 2 at any session width."""
    def expectation_values(self, terms: _PauliTerms) -> list[float]:
        """One exact value per term, `coeff · ⟨ψ|P|ψ⟩` (`Tr(ρP)` on a density matrix), in
        term order: `expectation` of each term alone, so they sum to `expectation(terms)`
        up to rounding. An empty list gives an empty list."""
    def sample(self, shots: int) -> NDArray[np.int64]:
        """Draws `shots` basis-state indices, shape `(shots,)`, without collapsing the state.

        Signed (`int64`) so the result works directly with `np.bincount` and indexing."""
    def truncation(self) -> Optional[_TruncationReport]:
        """For an MPS session, how much truncation the state has needed so far (a dict as
        returned by `run_mps`); `None` for the other methods."""

def statevector(
    circuit: Circuit,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> NDArray[np.complex128]:
    """Final state vector of a bound circuit without measurements (qubit 0 = bit 0 of the
    index), shape `(2**num_qubits,)`."""

def density_matrix(
    circuit: Circuit,
    noise: Optional[NoiseModel] = None,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> NDArray[np.complex128]:
    """Density matrix of a bound circuit without measurements (resets are channels), as a
    `(2**n, 2**n)` `complex128` array: `rho[r, c]` with qubit 0 = bit 0 of `r` and
    `c`. With `noise`, every gate error is applied exactly as a channel (no
    trajectories); readout errors do not change ρ. At most 14 qubits (4 GiB)."""

def outcome_average(
    circuit: Circuit,
    noise: Optional[NoiseModel] = None,
    max_branches: Optional[int] = None,
) -> tuple[NDArray[np.complex128], dict[str, float], float]:
    """The exact output of a bound circuit with measurements, control flow and optional
    `noise`, without sampling: `(rho, probabilities, dropped)`, where `rho` is the
    density matrix averaged over every outcome (`(2**n, 2**n)` `complex128`, as
    `density_matrix`), `probabilities` maps each final classical register (a bitstring,
    highest clbit first, as `run`'s counts) to its probability, and `dropped` is the
    total probability of paths dropped inside `while_loop` (0.0 without `while_loop`).
    Gate errors act as channels and readout errors as branches. Walks every outcome
    path: at most 14 qubits and `max_branches` paths (default 65 536), else `ValueError`."""

def run(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix", "auto"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
    memory: bool = False,
) -> Union[dict[str, int], tuple[dict[str, int], NDArray[np.uint8]]]:
    """Samples `shots` runs; keys are bitstrings with the highest clbit first. With
    `noise`, each shot samples its gate and readout errors (quantum trajectories).
    `method` is `"statevector"` (any circuit, up to 24 qubits), `"stabilizer"`
    (Clifford circuits, up to 10 000 qubits; Pauli and readout noise only), `"mps"`
    (any circuit, up to 1024 qubits, fast while entanglement stays low; `max_bond` and
    `truncation_threshold` set its truncation, see `run_mps`), `"density_matrix"`
    (any circuit, up to 12 qubits; gate errors applied exactly as channels, terminal
    measurements sampled once from ρ) or `"auto"` (the stabilizer, the state vector or
    MPS, chosen from the circuit and the noise, see `run_auto`; never the density
    matrix).

    With `memory=True` it returns `(counts, bits)` instead: the same counts, and every
    shot's register as a `(shots, num_clbits)` `uint8` array whose row `s` is shot `s`
    in the order it was drawn and whose column `i` is clbit `i` (not reversed as in the
    keys). A clbit no measurement wrote reads 0. The shots are the ones the counts tally,
    so the same seed gives the same counts with or without `memory`."""

def run_auto(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
) -> tuple[dict[str, int], Literal["stabilizer", "statevector", "mps"]]:
    """As `run(..., method="auto")`, and also returns the method that produced the counts
    (`"stabilizer"`, `"statevector"` or `"mps"`). Running with that method and the same
    seed and noise gives the same counts.

    The choice: the stabilizer when every gate is Clifford and the noise has no Kraus
    channel; the state vector up to 20 qubits; up to 24 qubits, MPS with its bond
    dimension capped at `2 ** (n // 2 - 5)`, or the state vector if the cap is reached
    (with gate noise, a cap first reached after the first shot is raised to 1.5 times
    its value instead, as long as the shots stay cheaper than the state vector); above 24
    qubits, MPS. A later Q-Core version may choose differently."""

def run_mps(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
) -> tuple[dict[str, int], _TruncationReport]:
    """As `run(..., method="mps")`, and also returns how much truncation the run needed:
    a dict with `discarded_weight` (summed over cuts), `fidelity_lower_bound`,
    `max_bond` (largest bond dimension reached) and `truncations` (cuts that dropped
    anything), each the worst over the shots.

    Truncation follows Aer: after each split, singular values are dropped while their
    squared sum stays within `truncation_threshold` (default 1e-16) of the split's
    weight, then at most `max_bond` (default: no cap) are kept."""

def expectation(
    circuit: Circuit,
    terms: _PauliTerms,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> float:
    """Exact `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense `(label, coeff)` or
    sparse `(letters, qubits, coeff)`."""

def pauli_propagation(
    circuit: Circuit,
    terms: _PauliTerms,
    min_coeff: float = 1e-6,
    max_terms: int = 1048576,
) -> _PauliPropagation:
    """`⟨ψ|O|ψ⟩` on up to 10 000 qubits by Pauli propagation: the observable's Pauli strings
    move back through the circuit, so the cost follows the number of strings, not the
    number of qubits. `terms` are as in `expectation`, of any width; the circuit must be
    bound and have no measurement, reset or control flow.

    Every rotation that is not Clifford can double the strings, so small ones are dropped:
    those with a coefficient below `min_coeff` (in the units of the observable) and the
    smallest beyond `max_terms`. The value is then approximate, and the dict says how far
    off it can be:

    - `value`: the expectation value;
    - `error_bound`: the exact value is within this distance, up to rounding. It is
      guaranteed, 0 when nothing was dropped, and usually far above the real error;
    - `bound_is_informative`: `False` when `error_bound` is no smaller than
      `observable_norm`. Then the error is not known: lower `min_coeff`, raise `max_terms`,
      or treat the value as a guess;
    - `observable_norm`: `Σ |coeff|`, the largest value any state gives;
    - `dropped_terms`, `peak_terms`: how often a string was dropped, and the most held;
    - `rotations`: the non-Clifford rotations the circuit came down to.

    It suits observables on few qubits and circuits that are shallow, close to Clifford or
    weakly rotating. No random numbers are drawn and the result does not depend on the
    thread count."""

def estimate(
    circuit: Circuit,
    terms: _PauliTerms,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
    allocation: Literal["equal", "weighted", "variance", "sampled"] = "equal",
    grouping: Literal["term_order", "largest_first"] = "term_order",
) -> _Estimate:
    """Shot-based estimate of `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense
    `(label, coeff)` or sparse `(letters, qubits, coeff)`.

    The terms are split into qubit-wise commuting groups (greedy, in term order, or by
    decreasing `|coeff|` with `grouping="largest_first"`); each group runs the circuit
    followed by a basis change (`h` for X, `sdg` then `h` for Y) and a measurement of
    its qubits. With `allocation="equal"` (the default) every group runs `shots` shots.
    With `"weighted"` or `"variance"`, `shots` is the total, at least 2 per group, split
    in proportion to each group's `Σ |coeff|` or to its standard deviation from a pilot
    round (a tenth of the shots, at least 2 per group). Returns a dict with `value`,
    `std_error` (from the per-group sample variances), `groups`, `shots` (as given) and
    `group_shots` (the shots each group ran). With `noise`, the basis-change gates get
    gate errors and the measured bits readout errors. `method`, `max_bond` and
    `truncation_threshold` are as in `run`. The circuit must have no measurement or
    reset; `shots` must be at least 2."""

def gradient(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
) -> tuple[float, list[float]]:
    """Exact `⟨O⟩` and its gradient with respect to the circuit's parameters by adjoint
    differentiation, returning `(value, gradient)`.

    Parameter `i` takes `values[i]` (`len(values)` must equal `circuit.num_params`); a
    parameter used nowhere gets 0. `terms` are dense `(label, coeff)` or sparse
    `(letters, qubits, coeff)`, as in `expectation`. The circuit must have no
    measurement, reset or control flow."""

def parameter_shift(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
    allocation: Literal["equal", "weighted", "variance", "sampled"] = "equal",
    grouping: Literal["term_order", "largest_first"] = "term_order",
) -> tuple[list[float], list[float]]:
    """Shot-based gradient of `⟨O⟩` by the parameter-shift rule, returning
    `(gradient, std_errors)`.

    Each occurrence `θ_j = coeff_j · values[i]` of a parameter in `circuit` is shifted by
    `±π/2` and estimated with `shots` shots, adding `coeff_j · (E₊ − E₋) / 2` to
    component `i`. The seeds of the runs come from one seeded stream (from `seed`) in
    occurrence order (`+` before `−`), so the same seed and options give the same
    gradient. Cost: `2 × occurrences` estimates, each measuring every qubit-wise
    commuting group of the observable. `terms`, `noise`, `method`, `max_bond`,
    `truncation_threshold`, `allocation` and `grouping` are as in `estimate`; the circuit
    must have no measurement, reset or control flow."""

def hessian(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
) -> tuple[float, list[float], NDArray[np.float64]]:
    """Exact `⟨O⟩`, its gradient and its Hessian with respect to the circuit's parameters,
    returning `(value, gradient, hessian)` with `hessian` a `(P, P)` `float64` array.

    Per occurrence of a parameter, two adjoint passes with only that angle shifted by
    `±π/2` give one row of the Hessian exactly (the parameter-shift rule on the adjoint
    gradient); cost `1 + 2 × occurrences` adjoint passes. The result is symmetric and the
    same for every thread count. `value` and `gradient` equal `gradient(...)`'s. `terms`
    and `values` are as in `gradient`; the circuit must have no measurement, reset or
    control flow."""

def parameter_shift_hessian(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
    allocation: Literal["equal", "weighted", "variance", "sampled"] = "equal",
    grouping: Literal["term_order", "largest_first"] = "term_order",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Shot-based Hessian of `⟨O⟩` by the second-order parameter-shift rule, returning
    `(hessian, std_errors)`, both `(P, P)` `float64` arrays.

    Per pair of occurrences `j < k` the circuit runs with both angles shifted by `±π/2`
    (`(E₊₊ − E₊₋ − E₋₊ + E₋₋)/4`), per occurrence with its angle shifted by `π` and
    unshifted (`(E(θ+π) − E(θ))/2`), each run an `estimate` with `shots` shots. The seeds
    come from one seeded stream (from `seed`), pairs in occurrence order, so the same seed
    and options give the same Hessian. Cost: `2 × occurrences²` estimates. The other
    arguments are as in `parameter_shift`."""

def metric_tensor(
    circuit: Circuit,
    values: list[float],
    approx: Literal["full", "block", "diag"] = "full",
    shots: Optional[int] = None,
    seed: int = 0,
) -> NDArray[np.float64]:
    """The Fubini–Study metric tensor `g` of the circuit's final state at `values`, a
    `(P, P)` `float64` array (the quantum Fisher information is `4 g`).

    `g[a, b] = Re(⟨∂_a ψ|∂_b ψ⟩ − ⟨∂_a ψ|ψ⟩⟨ψ|∂_b ψ⟩)`, exact on the state vector, symmetric
    and positive semidefinite; cost about one forward pass per parameter occurrence. The
    circuit must have no measurement, reset or control flow.

    `approx` picks the part: `"full"` (every entry), `"block"` (the pairs of gates within
    one layer of generators read in one product basis) or `"diag"` (each gate with itself
    only). A part drops pairs of gates, not of parameters, then applies the chain rule: it
    is positive semidefinite, and equals the full metric's entries when no parameter is
    used twice. Without `shots` it is exact. With `shots` per circuit it is estimated on
    the state-vector simulator with `seed`: the full metric by the parameter-shift rule on
    the fidelity (it can be indefinite), the parts from sample covariances. `shots` below
    2 is a `ValueError`."""

def natural_gradient(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
    regularization: float,
) -> tuple[float, list[float], list[float]]:
    """The natural-gradient direction of `⟨O⟩`, returning `(value, gradient, direction)`.

    `direction` solves `(g + regularization · I) x = gradient`, where `g` is
    `metric_tensor(circuit, values)`, by a Cholesky factorisation. `regularization` must
    be finite and at least 0; a matrix that is not positive definite (for example
    `regularization = 0` with a redundant parameter) raises `ValueError`. It is a step
    direction, not an optimizer."""

def metric_evaluation(
    circuit: Circuit,
    terms: _PauliTerms,
    values: list[float],
) -> tuple[float, list[float], NDArray[np.float64]]:
    """The exact `⟨O⟩`, its gradient and the metric tensor in one call, returning
    `(value, gradient, metric)` with `metric` a `(P, P)` `float64` array: what
    `minimize(..., method="qng")` wants from `fun`.

    `value` and `gradient` equal `gradient(...)`'s and `metric` equals
    `metric_tensor(circuit, values)`. `terms` and `values` are as in `gradient`; the
    circuit must have no measurement, reset or control flow."""

def minimize(
    fun: Union[
        Callable[
            [list[float]],
            Union[
                float,
                tuple[float, Sequence[float]],
                tuple[float, Sequence[float], Union[NDArray[np.float64], Sequence[Sequence[float]]]],
                Evaluation,
            ],
        ],
        Callable[
            [list[float], Request],
            Union[
                float,
                tuple[float, Sequence[float]],
                tuple[float, Sequence[float], Union[NDArray[np.float64], Sequence[Sequence[float]]]],
                Evaluation,
            ],
        ],
    ],
    x0: Sequence[float],
    method: Literal[
        "gradient_descent",
        "adam",
        "lbfgs",
        "spsa",
        "nelder_mead",
        "qng",
        "newton",
        "newton_cg",
        "trust_ncg",
        "lbfgs_b",
        "icans",
        "qnspsa",
        "cobyla",
        "cma_es",
    ] = "lbfgs",
    jac: Optional[bool] = None,
    pass_request: bool = False,
    **options: _OptimizerOption,
) -> OptimizeResult:
    """Minimizes `fun` from `x0` and returns an `OptimizeResult`.

    `fun(x)` takes a list of floats and returns a float, or with `jac=True` a
    `(value, gradient)` pair, so `lambda x: qcore.gradient(circuit, terms, x)` is a valid
    `fun`. `method` is `"gradient_descent"` (with `momentum`), `"adam"`, `"lbfgs"`,
    `"spsa"`, `"nelder_mead"`, `"qng"`, `"newton"`, `"newton_cg"`, `"trust_ncg"`,
    `"lbfgs_b"`, `"icans"`, `"qnspsa"`, `"cobyla"` or `"cma_es"`; `jac` defaults to `True`
    for every method but `"spsa"`, `"nelder_mead"`, `"qnspsa"`, `"cobyla"` and `"cma_es"`,
    which never read a gradient. The options are the keyword names
    of the method (`learning_rate`, `momentum`, `beta1`, `beta2`, `epsilon`, `memory`,
    `max_line_search_steps`, `a`, `c`, `big_a`, `alpha`, `gamma`, `seed`, and for all
    `max_iterations`, `gradient_tolerance` and `value_tolerance` except SPSA's,
    Nelder–Mead's, COBYLA's and CMA-ES's); an unknown method or option is a `ValueError`,
    and an exception in `fun` propagates unchanged.

    `bounds=[(lower, upper), ...]`, with `None` for an open side, keeps every evaluated
    point in the box for `"gradient_descent"`, `"adam"`, `"spsa"`, `"nelder_mead"`,
    `"lbfgs_b"` and `"cma_es"` (a start outside it is a `ValueError`; `"lbfgs"` takes no
    bounds). `"lbfgs"` takes `line_search="armijo"` (the default) or `"strong_wolfe"`. `"spsa"` takes
    `resamplings` (perturbations averaged per step, default 1) and gain calibration,
    which runs when `calibration_steps > 0` with `target_magnitude` (default 0.1) and its
    own `calibration_seed` (default 0). `"nelder_mead"` follows SciPy's algorithm with
    `adaptive`, `xatol`, `fatol`, `max_iterations`, `max_evaluations` and
    `initial_simplex`. Every addition is off by default, so a run without these options
    gives the same result as before. A run is deterministic: the same `fun`, `x0` and
    options give the same result, and the only randomness of SPSA and CMA-ES is `seed`
    (and SPSA's `calibration_seed`).

    `"qng"` (quantum natural gradient) solves `(g + regularization · I) d = gradient` and
    steps to `x − learning_rate · d`, or with `backtracking=True` halves the step from
    `learning_rate` until the Armijo condition holds; its `fun` returns
    `(value, gradient, metric)`, so `lambda x: qcore.metric_evaluation(circuit, terms, x)`
    is a valid `fun`, and it takes `learning_rate` (default 0.1), `regularization`
    (1e-3), `backtracking` (`False`), `max_line_search_steps` (30) and `max_iterations`
    (1000). With `pass_request=True` it also takes `metric` (`"full"`, `"block"` or
    `"diag"`: the part of the metric each request asks for), `value_shots`,
    `gradient_shots` (shots per component) and `metric_shots` (each `None`: the cost
    chooses) and `shot_budget` (stop with `reason="shot_budget"` before an iteration whose
    predicted shots, the previous iteration's spend, would pass it; the cost must report
    shots, else `ValueError`); a shot option without `pass_request=True` is a
    `ValueError`. `absolute_metric=True` solves `(|g| + regularization · I) d = gradient`
    with `|g|` from `g`'s eigendecomposition, so an indefinite sampled metric still gives
    a step. `"newton"` (damped Newton) adds a multiple of the identity to the Hessian until
    its Cholesky factorisation succeeds and backtracks from a full step on the Armijo
    condition; its `fun` returns `(value, gradient, hessian)`, so
    `lambda x: qcore.hessian(circuit, terms, x)` is a valid `fun`, and it takes
    `max_line_search_steps` (30) and `max_iterations` (100). The matrix is a `(P, P)`
    NumPy array or nested lists, of which only the lower triangle is read; neither method
    takes `bounds` or `jac=False`, and a `fun` that returns a pair is a `ValueError`.

    `"newton_cg"` (SciPy's `Newton-CG`) solves each Newton step by truncated conjugate
    gradients and takes a Wolfe line search; it takes `max_iterations` (1000),
    `step_tolerance` (1e-5: stops with `reason="step_tolerance"` when the step's 1-norm
    is at most `P · step_tolerance`), `gradient_tolerance` (1e-8, max-norm; 0 turns it
    off), `value_tolerance` (0), `max_cg_iterations` (`None`: `20·P`), `armijo` (1e-4)
    and `curvature` (0.9). `"trust_ncg"` (SciPy's `trust-ncg`) solves each step by
    Steihaug's conjugate gradients inside a trust region; it takes `initial_radius` (1),
    `max_radius` (1000), `eta` (0.15, in `[0, 0.25)`), `max_iterations` (1000),
    `gradient_tolerance` (1e-4, on the gradient's 2-norm) and `value_tolerance` (0). Both
    read only Hessian–vector products of the lower triangle; their `fun` returns
    `(value, gradient, hessian)` as for `"newton"`, and neither takes `bounds` or
    `jac=False`. `"lbfgs_b"` (SciPy's `L-BFGS-B`) is limited-memory BFGS with box
    bounds; its `fun` returns `(value, gradient)` (`jac=False` is a `ValueError`), and it
    takes `memory` (10), `max_iterations` (15000), `max_evaluations` (15000: stops with
    `reason="max_evaluations"` once the calls exceed it), `gradient_tolerance` (1e-5, on
    the projected gradient's max-norm), `value_tolerance` (2.220446049250313e-9, SciPy's
    relative reduction test, on by default), `max_line_search_steps` (20) and `bounds`.
    Options out of range (for example `eta=0.3` or `armijo >= curvature`) are a
    `ValueError` with SciPy's condition.

    With `pass_request=True`, every method calls `fun(x, request)` with a `Request`
    saying what the call needs (the gradient, metric or Hessian, and shots), so a costly
    `fun` computes only that; `qcore.exact_cost` and `qcore.shot_cost` build such a
    `fun`. Any `fun` may return an `Evaluation` in place of a tuple; `shots` then sums
    the shots each `Evaluation` reports.

    `"icans"` (iCANS) is gradient descent that picks each parameter's gradient shots per
    iteration from running averages of the gradient and its per-shot variance. It needs
    `pass_request=True` and a `fun` returning an `Evaluation` with
    `gradient_std_errors` (`qcore.shot_cost`'s does), and takes `lipschitz` (required: a
    Lipschitz constant of the gradient; `Σ|c_k|` bounds it for Pauli rotations),
    `learning_rate` (0.1, below `2 / lipschitz`), `min_shots` (2), `mu` (0.99), `bias`
    (1e-6), `value_shots` (100), `max_iterations` (100) and `shot_budget` (`None`: stops
    with `reason="shot_budget"` before the requested shots, final evaluation included,
    would pass it). Over `shot_cost(..., allocation="sampled")` it is Rosalin.
    `"qnspsa"` (quantum-natural SPSA) preconditions SPSA's step by a running estimate of
    the metric from four fidelities per iteration; it takes SPSA's options without
    calibration, `regularization` (1e-2) and a required `fidelity=callable(x, y)`, for
    example `lambda x, y: qcore.fidelity(circuit, x, y)`; its `fun` returns a float.

    `"cobyla"` (SciPy 1.15.3's `COBYLA`) minimizes under constraints without a gradient, by
    linear models of the cost and the constraints in a shrinking trust region; its `fun`
    returns a float. `constraints` is a list of SciPy's dictionaries
    `{"type": "ineq", "fun": g}` (every value of `g(x)` at least 0) and
    `{"type": "eq", "fun": h}` (every value of `h(x)` zero, as the two inequalities
    `h(x) >= 0` and `-h(x) >= 0`), whose functions take a list of floats and return a float
    or a sequence of floats; an exception in one propagates unchanged. It also takes
    `initial_radius` (1, a reasonable first change of every parameter), `final_radius`
    (1e-4, roughly the accuracy in `x`), `max_evaluations` (1000, at least `P + 1`),
    `feasibility_tolerance` (2e-4, the largest violation of a converged result) and
    `bounds`. **Bounds and constraints hold at the end, not during the run: unlike the
    other methods with `bounds`, `"cobyla"` evaluates `fun` outside the box**, though `x0`
    must lie in it. `OptimizeResult.max_violation` is the violation at the returned `x`. A
    run that reaches `final_radius` ends with `reason="radius_tolerance"`, or
    `"infeasible"` when no evaluated point is within the tolerance; `converged=False` with
    `"radius_tolerance"` means that `x` is an earlier point within the tolerance, which can
    be far from the minimum. A smaller `final_radius` is the remedy for both.

    `"cma_es"` (CMA-ES, the covariance matrix adaptation evolution strategy) draws a
    population of points per generation from a normal distribution and moves the
    distribution towards the better ones. Only the ranking of the costs enters, so it suits
    a `fun` that is noisy or has no gradient; with exact gradients `"lbfgs"` needs far fewer
    evaluations. Its `fun` returns a float. It takes `initial_step` (0.5, the first standard
    deviation of every parameter: about a third of the distance within which the minimum is
    expected), `population` (`None`: `4 + floor(3 ln P)`; at least 4, and larger helps with
    noise and local minima), `max_evaluations` (`None`: `100 λ + 150 (P + 3)² √λ` for a
    population `λ`, 21588 for 4 parameters: set it for a noisy `fun`, whose run goes on long
    after the noise hides all progress), `value_tolerance` (1e-12, the spread of the recent
    costs), `step_tolerance` (1e-11, the standard deviation of every parameter), `seed` (0),
    `return_mean` (`False`) and `bounds`, which no evaluation leaves. It returns the best
    evaluated point with the cost seen there, which is biased low for a noisy `fun`; with
    `return_mean=True` it ends with one more evaluation, at the final mean of the
    distribution, and returns that. `reason="diverged"` means that `fun` has no minimum or
    that `initial_step` was far too small."""

def exact_cost(circuit: Circuit, terms: _PauliTerms) -> ExactCost:
    """A cost for `minimize(..., pass_request=True)` that computes `⟨O⟩` exactly and only
    the parts each request asks for: the value by `expectation`, the gradient by adjoint
    differentiation, the metric by `metric_tensor`, the Hessian by `hessian`.

    Returns a callable `cost(x, request)` giving an `Evaluation` (no shots or standard
    errors: it is exact). `terms` are as in `expectation`; the circuit must have no
    measurement, reset or control flow."""

def shot_cost(
    circuit: Circuit,
    terms: _PauliTerms,
    default_shots: int,
    seed: int = 0,
    allocation: Literal["equal", "weighted", "variance", "sampled"] = "equal",
) -> ShotCost:
    """A cost for `minimize(..., pass_request=True)` that estimates `⟨O⟩` from shots on the
    state-vector simulator, and the gradient, when requested, by the parameter-shift rule
    with shots per component.

    Returns a callable `cost(x, request)` giving an `Evaluation`. The value takes the
    request's `value_shots` (or `default_shots`); gradient component `i` takes
    `gradient_shots[i]` (or `default_shots`) per shifted estimate. Each `Evaluation`
    reports the shots its estimates ran and the standard errors of the value and of each
    gradient component. `allocation` is as in `estimate`; with `"sampled"` (one term
    drawn per shot by `|c_k| / Σ|c_k|`) and `method="icans"` this is Rosalin.

    Every call draws two seeds from one stream started at `seed`, the value's then the
    gradient's, so call `n` gets the same seeds whatever earlier calls asked for. A
    Hessian request, or `gradient_shots` of the wrong length, is a `ValueError`."""

def fidelity(
    circuit: Circuit,
    x: Sequence[float],
    y: Sequence[float],
    shots: Optional[int] = None,
    seed: int = 0,
) -> float:
    """`|⟨ψ(x)|ψ(y)⟩|²` for the circuit's final states at parameters `x` and `y`.

    Without `shots` it is exact, from two state vectors. With `shots` it is estimated by
    running `U(y)† U(x)` and counting the all-zero outcomes (the compute–uncompute
    method), with `seed`; the estimate's standard error is `√(F(1 − F) / shots)`. The
    circuit must have no measurement, reset or control flow (`ValueError`); `shots`
    below 2 is a `ValueError`. `fidelity=lambda x, y: qcore.fidelity(circuit, x, y)` is
    what `minimize(..., method="qnspsa")` takes."""

def trotter(
    terms: _PauliTerms,
    num_qubits: int,
    time: _Angle,
    steps: int = 1,
    order: Literal[1, 2, 4, 6, 8, 10, 12] = 1,
) -> Circuit:
    """Trotter circuit for `e^{-i H time}` on `num_qubits` qubits with `steps` steps of
    `order`: 1 for Lie–Trotter, 2 for second-order Suzuki, or an even order from 4 to 12
    for Suzuki's recursion (rotation for rotation as Qiskit's `SuzukiTrotter`).

    `terms` are dense `(label, coeff)` or sparse `(letters, qubits, coeff)`, as in
    `expectation`, taken in order; `time` is a float or a `Param`. Identity terms are
    left out, so the state equals Qiskit's `PauliEvolutionGate` times `e^{+i c_I t}`."""

def controlled(circuit: Circuit) -> Circuit:
    """Controlled form of `circuit` with one extra control qubit: control is qubit 0 and
    circuit qubit `q` becomes qubit `q + 1` (as Qiskit's `QuantumCircuit.control()`).

    Parametric angles stay parametric; measurements, resets and control flow raise
    `ValueError`."""

def phase_estimation(num_evaluation: int, unitary: Circuit) -> Circuit:
    """Quantum phase-estimation circuit for `unitary` with `num_evaluation` evaluation
    qubits.

    Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
    with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
    measurement included. Uses Qiskit's bit order (evaluation qubit 0 is the most
    significant bit of the phase, so count keys equal Qiskit's); decode an outcome with
    `phase_from_bits`."""

def phase_estimation_powers(num_evaluation: int, powers: list[Circuit]) -> Circuit:
    """Quantum phase-estimation circuit with caller-supplied powers `powers[j] = U^{2^j}`.

    Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
    with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
    measurement included. Uses Qiskit's bit order (count keys equal Qiskit's); decode an
    outcome with `phase_from_bits`."""

def iterative_phase_estimation(num_bits: int, powers: list[Circuit]) -> Circuit:
    """Iterative phase-estimation circuit: the `num_bits` bits of the phase read one at a
    time through a single ancilla, with `powers[j] = U^{2^j}` as in
    `phase_estimation_powers`.

    Qubit 0 is the ancilla and the target register follows, starting in `|0…0⟩`; the
    circuit has `num_bits` classical bits and measures and resets the ancilla itself, with
    classically conditioned phase corrections. Clbit `j` holds the same bit as in
    `phase_estimation`, so count keys and their probabilities match it key for key; decode
    an outcome with `phase_from_bits`."""

def iterative_phase_estimation_from(
    num_bits: int, prep: Circuit, powers: list[Circuit]
) -> Circuit:
    """As `iterative_phase_estimation`, with `prep` (a circuit on the target register)
    applied to the target register first."""

def phase_from_bits(bits: int, num_evaluation: int) -> float:
    """Decodes an evaluation register value `bits` into the phase `k / 2**num_evaluation`.

    `bits` is the evaluation register value (bit `j` is clbit `j`, i.e. evaluation
    qubit `j`), in Qiskit's bit order: for example `int("110", 2)` gives `0.375` for 3
    evaluation qubits."""

def simon(n: int, secret: int) -> Circuit:
    """Simon circuit for the hidden string `secret` (non-zero, below `2**n`).

    Input qubits are `0..n`, output qubits `n..2n`, and the `n` classical bits are for the
    input register; no measurement is included. The oracle is `f(x) = x XOR x_j * secret`
    with `j` the lowest set bit of `secret`. Sample the input register with `run`, then
    give the distinct non-zero outcomes (as integers) to `simon_recover`. A zero secret
    raises `ValueError`: the function would not be two-to-one."""

def simon_recover(n: int, samples: list[int]) -> Optional[int]:
    """The non-zero string orthogonal (mod 2) to every sample, or `None`.

    `samples` are outcomes of the input register as integers (a count key `"101"` is
    `int("101", 2)`). `None` means the samples do not determine the string yet: they span
    fewer than `n - 1` dimensions, or all `n`. Raises `ValueError` for an invalid `n` or a
    sample that does not fit in `n` bits."""

def good_state_oracle(num_qubits: int, good: list[int]) -> Circuit:
    """Phase oracle on `num_qubits` qubits that flips the sign of each basis state in `good`.

    Qubit `q` is bit `q` of a state. The circuit holds no measurement, so `controlled` and
    `grover_operator` accept it. Raises `ValueError` for an empty or duplicated list or a
    state that does not fit."""

def grover_operator(state_prep: Circuit, oracle: Circuit) -> Circuit:
    """The Grover operator `Q = A (2|0><0| - I) A^dagger chi` on the state qubits, with the
    sign written into the circuit so its eigenphases are `+-2*theta` where
    `a = sin(theta)**2` is the probability of a good outcome.

    `state_prep` is `A` and `oracle` the phase oracle `chi`, both on the same qubits;
    either holding a measurement, reset or control flow raises `ValueError`."""

def grover_power(state_prep: Circuit, oracle: Circuit, k: int) -> Circuit:
    """`state_prep`, then `grover_operator` applied `k` times, with one classical bit per
    qubit and no measurement; the caller measures and decides which outcomes are good.
    The good outcome has probability `sin((2k + 1) * theta)**2`. Feed the counts to `mlae`."""

def amplitude_estimation(num_evaluation: int, state_prep: Circuit, oracle: Circuit) -> Circuit:
    """Amplitude estimation: `state_prep`, then phase estimation of the Grover operator with
    `num_evaluation` evaluation qubits.

    Evaluation qubits are `0..num_evaluation`, the state qubits follow, and there are
    `num_evaluation` classical bits (no measurement included). Read an outcome with
    `amplitude_from_bits`."""

def amplitude_from_bits(bits: int, num_evaluation: int) -> float:
    """Decodes an evaluation register value `bits` of `amplitude_estimation` into the
    amplitude estimate `sin(pi * phase)**2`, with `phase` as `phase_from_bits` reads it."""

def mlae(data: list[tuple[int, int, int]]) -> AmplitudeEstimate:
    """Maximum-likelihood amplitude estimate from good-outcome counts at several Grover
    powers.

    `data` is a list of `(k, shots, hits)`: `hits` of `shots` runs of `grover_power(k)`
    ended in a good state. The result is a pure function of `data` (no randomness). Include
    `k = 0`: data at a single power `k > 0` cannot tell `theta` from its aliases. Raises
    `ValueError` for empty data, zero shots or more hits than shots."""

def default_evaluation_qubits(n: int) -> int:
    """`2 * ceil(log2(n))`, the number of evaluation qubits that guarantees the
    continued-fraction step of `order_from_bits` (12 qubits in all for `n = 15`)."""

def modular_multiplier(c: int, n: int) -> Circuit:
    """Circuit for the permutation `|y> -> |c * y mod n>` (identity for `y >= n`) on
    `ceil(log2(n))` qubits.

    Raises `ValueError` unless `3 <= n < 2**32`, `1 <= c < n` and `gcd(c, n) == 1`."""

def iterative_order_finding(a: int, n: int, num_evaluation: int) -> Circuit:
    """Order finding for `a` modulo `n` with one control qubit, read `num_evaluation` times.

    Qubit 0 is the control, measured and reset after each bit; the next `ceil(log2(n))`
    hold the target register (starting in `|1>`), so 35 needs 7 qubits where
    `order_finding` needs 18. The measurements are part of the circuit, and classical bit
    `j` has the probabilities of evaluation qubit `j` of `order_finding`, so
    `order_from_bits` reads an outcome of either. Raises `ValueError` as `order_finding`
    does."""

def order_finding(a: int, n: int, num_evaluation: int) -> Circuit:
    """Order finding for `a` modulo `n` with `num_evaluation` evaluation qubits.

    Qubits `0..num_evaluation` evaluate, the next `ceil(log2(n))` hold the target register
    (starting in `|1>`), and there are `num_evaluation` classical bits for the evaluation
    register (no measurement included). Raises `ValueError` unless `3 <= n < 2**32`,
    `1 < a < n` and `gcd(a, n) == 1`. Read an outcome with `order_from_bits`;
    `default_evaluation_qubits(n)` is a safe size."""

def order_from_bits(bits: int, num_evaluation: int, a: int, n: int) -> Optional[int]:
    """The order `r` (`a**r % n == 1`) suggested by one measurement `bits` of the evaluation
    register, or `None` when the continued fractions give no valid order.

    `bits` is read as `phase_from_bits` reads it. Raises `ValueError` for an invalid `a`
    or `n`, an invalid `num_evaluation`, or `bits` that does not fit in it."""

def factors_from_order(a: int, r: int, n: int) -> Optional[tuple[int, int]]:
    """The two non-trivial factors `(p, q)` of `n` (ascending) that the order `r` of `a`
    gives, or `None` when `r` is odd, wrong, or yields only trivial factors.

    Raises `ValueError` for an invalid `a` or `n`."""

def qaoa_maxcut(n: int, edges: list[_Edge], reps: int) -> Circuit:
    """QAOA MaxCut ansatz; parameters are `[γ_0..γ_{p-1}, β_0..β_{p-1}]`."""

def maxcut_observable(n: int, edges: list[_Edge]) -> _DensePauliTerms:
    """The cut-value observable `Σ w/2 (I − Z_i Z_j)` as `(label, coeff)` pairs."""

def from_qasm3(text: str) -> Circuit:
    """Parses OpenQASM 3 in Q-Core's subset, e.g. the output of `qiskit.qasm3.dumps`."""
