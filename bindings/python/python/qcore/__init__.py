# The compiled extension is the `qcore.qcore` submodule; this package re-exports it
# so the type stubs (`__init__.pyi`) and `py.typed` ship inside the same package.
from .qcore import *  # noqa: F401,F403
from .qcore import __all__, __doc__  # noqa: F401

# `qcore.expr` is the `Expr` class: its static methods are the Qiskit-named constructors
# (`expr.add(n, 1)`, `expr.equal(n, 3)`), so `from qcore import expr` reads as Qiskit's.
from .qcore import Expr as expr  # noqa: F401,E402
