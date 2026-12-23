"""Generate SciPy reference data for Q-Core's optimizer tests (M22, M25 and M29).

Designs: `docs/optimizer-extensions.md` (#317), section D6,
`docs/newton-cg-lbfgsb.md` (#386), section D6, and `docs/cobyla-constraints.md`
(#461), section D5. Writes:

- fixtures/scipy/nelder_mead.json — runs of scipy.optimize.minimize(method="Nelder-Mead")
  with every evaluated point and value in call order (recorded by wrapping the cost),
  the iteration and evaluation counts, the result and the final simplex;
- fixtures/scipy/wolfe.json — calls of SciPy's strong-Wolfe line search
  (scalar_search_wolfe2, the search line_search_wolfe2 runs) with every trial step
  length and value, the derivative calls, and the accepted step;
- fixtures/scipy/trust_ncg.json, newton_cg.json and lbfgsb.json — runs of
  minimize(method="trust-ncg" / "Newton-CG" / "L-BFGS-B") with every call of the cost
  (and of its gradient and Hessian) in order, the iterates from the callback, and the
  result; Newton-CG also lists which line search (dcsrch or the wolfe2 fallback) took
  each step;
- fixtures/scipy/dcsrch.json — direct calls of SciPy's DCSRCH (MINPACK-2's dcsrch) on
  one-dimensional functions, with every trial;
- fixtures/scipy/cobyla.json — runs of minimize(method="COBYLA") with every evaluated
  point, cost and constraint value in call order, the options, the result, and
  `stable`, the number of leading evaluations that rounding noise leaves in place.

The cost functions are scalar Python expressions with explicit products (no `**`, no
NumPy reductions), written in the order Q-Core's Rust tests evaluate them, so both
sides compute the same values bit for bit and the runs' decisions agree.

NumPy's argsort is not stable, so the order of two vertices with equal values could
depend on NumPy's sort kernel. Q-Core sorts stably; the Nelder–Mead runs go through an
argsort that fails when NumPy's order differs from the stable one, and a case that meets
such a tie is an error, not a fixture.

SciPy's M25 methods sum with NumPy and BLAS, Q-Core sequentially, so a rounding
difference could flip one of their branch tests. The generator re-traces trust-ncg and
Newton-CG with sequential sums (SciPy's own scalar line searches on φ computed here)
and keeps a case only if the re-trace stays within 1e-12 of SciPy's iterates; for
every method, and for the line-search trials of the compiled L-BFGS-B, a branch test
whose two sides lie within 1e-9 of each other is an error, not a fixture.

The compiled Fortran of COBYLA hides its branch tests, so no margin can be checked.
Instead each case is run again 100 times with fixed seeds and every cost and constraint
value moved by at most one unit in the last place. The values of a box stay as they
are: SciPy computes them itself, and each is one subtraction, which the port repeats bit
for bit. A case whose
runs all keep every point within 1e-10 (and end alike) is a whole run; any other is a
prefix, which stores its first `stable` evaluations only. SciPy 1.16 replaced the
Fortran with other code, so cobyla.json is for SciPy 1.15.3 only.

Run: .venv-fixtures/bin/python -I tools/gen_scipy_fixtures.py
"""

import json
import math
import random
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.optimize._optimize as scipy_optimize_module
from scipy.optimize import Bounds, minimize
from scipy.optimize._dcsrch import DCSRCH
from scipy.optimize._linesearch import scalar_search_wolfe1, scalar_search_wolfe2

ROOT = Path(__file__).resolve().parent.parent
OUT_NM = ROOT / "fixtures/scipy/nelder_mead.json"
OUT_WOLFE = ROOT / "fixtures/scipy/wolfe.json"
OUT_TRUST_NCG = ROOT / "fixtures/scipy/trust_ncg.json"
OUT_NEWTON_CG = ROOT / "fixtures/scipy/newton_cg.json"
OUT_LBFGSB = ROOT / "fixtures/scipy/lbfgsb.json"
OUT_DCSRCH = ROOT / "fixtures/scipy/dcsrch.json"
OUT_COBYLA = ROOT / "fixtures/scipy/cobyla.json"

GENERATOR = {
    "script": "tools/gen_scipy_fixtures.py",
    "scipy": scipy.__version__,
    "numpy": np.__version__,
}

# ---------------------------------------------------------------------------
# Cost functions. Each takes a sequence of floats and returns (value, gradient);
# the Rust tests write the same expressions in the same order.


def quadratic2(x):
    """(x0 − 1)² + 4·(x1 + 2)² + x0·x1."""
    a = x[0] - 1.0
    b = x[1] + 2.0
    value = a * a + 4.0 * (b * b) + x[0] * x[1]
    gradient = [2.0 * a + x[1], 8.0 * b + x[0]]
    return value, gradient


def quadratic4(x):
    """Σ c_i (x_i − t_i)² with c = (1, 2, 5, 10), t = (1, −1, 0.5, 2)."""
    c = (1.0, 2.0, 5.0, 10.0)
    t = (1.0, -1.0, 0.5, 2.0)
    value = 0.0
    gradient = []
    for i in range(4):
        d = x[i] - t[i]
        value = value + c[i] * (d * d)
        gradient.append(2.0 * c[i] * d)
    return value, gradient


def rosenbrock2(x):
    """100·(x1 − x0²)² + (1 − x0)²."""
    a = x[1] - x[0] * x[0]
    b = 1.0 - x[0]
    value = 100.0 * (a * a) + b * b
    gradient = [-400.0 * x[0] * a - 2.0 * b, 200.0 * a]
    return value, gradient


def rosenbrock3(x):
    """Σ_{i<2} 100·(x_{i+1} − x_i²)² + (1 − x_i)², summed in order of i."""
    value = 0.0
    gradient = [0.0, 0.0, 0.0]
    for i in range(2):
        a = x[i + 1] - x[i] * x[i]
        b = 1.0 - x[i]
        value = value + (100.0 * (a * a) + b * b)
        gradient[i] = gradient[i] + (-400.0 * x[i] * a - 2.0 * b)
        gradient[i + 1] = gradient[i + 1] + 200.0 * a
    return value, gradient


def outside_box2(x):
    """(x0 − 2)² + 3·(x1 + 3)², minimum (2, −3), outside the box [−1, 1]²."""
    a = x[0] - 2.0
    b = x[1] + 3.0
    value = a * a + 3.0 * (b * b)
    gradient = [2.0 * a, 6.0 * b]
    return value, gradient


def linear1(x):
    """−x0: unbounded below, so no step meets the curvature condition."""
    return -x[0], [-1.0]


FUNCTIONS = {
    "quadratic2": quadratic2,
    "quadratic4": quadratic4,
    "rosenbrock2": rosenbrock2,
    "rosenbrock3": rosenbrock3,
    "outside_box2": outside_box2,
    "linear1": linear1,
}


# ---------------------------------------------------------------------------
# Nelder–Mead


class TieError(RuntimeError):
    pass


def tie_checking_numpy():
    """A stand-in for the `np` that SciPy's Nelder–Mead module uses, whose argsort
    fails when its order differs from a stable sort."""

    def argsort(a, *args, **kwargs):
        order = np.argsort(a, *args, **kwargs)
        stable = np.argsort(a, kind="stable")
        if not np.array_equal(order, stable):
            raise TieError(f"unstable order of tied vertices: {np.asarray(a).tolist()}")
        return order

    proxy = types.SimpleNamespace()
    proxy.__dict__.update({k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    proxy.argsort = argsort
    return proxy


# name, function, start, options (SciPy names), bounds as (lower, upper) pairs or None
NM_CASES = [
    ("quadratic2_standard", "quadratic2", [0.0, 0.5], {"xatol": 1e-8, "fatol": 1e-8}, None),
    ("quadratic4_standard", "quadratic4", [0.3, 0.2, -0.4, 1.0], {"xatol": 1e-8, "fatol": 1e-8}, None),
    ("quadratic4_adaptive", "quadratic4", [0.3, 0.2, -0.4, 1.0],
     {"xatol": 1e-8, "fatol": 1e-8, "adaptive": True}, None),
    ("rosenbrock2_standard", "rosenbrock2", [-1.2, 1.0], {"xatol": 1e-8, "fatol": 1e-8}, None),
    # In two dimensions the adaptive coefficients equal the standard ones, so the
    # adaptive Rosenbrock case runs in three.
    ("rosenbrock3_standard", "rosenbrock3", [-1.2, 1.0, 0.8], {"xatol": 1e-8, "fatol": 1e-8}, None),
    ("rosenbrock3_adaptive", "rosenbrock3", [-1.2, 1.0, 0.8],
     {"xatol": 1e-8, "fatol": 1e-8, "adaptive": True}, None),
    ("rosenbrock2_iteration_limit", "rosenbrock2", [-1.2, 1.0],
     {"xatol": 1e-8, "fatol": 1e-8, "maxiter": 40}, None),
    ("rosenbrock2_default_tolerances", "rosenbrock2", [-1.2, 1.0], {}, None),
    ("quadratic2_initial_simplex", "quadratic2", [0.0, 0.0],
     {"xatol": 1e-8, "fatol": 1e-8,
      "initial_simplex": [[0.5, 0.5], [1.5, 0.25], [0.75, -1.0]]}, None),
    ("outside_box2_bounded", "outside_box2", [0.5, 0.25],
     {"xatol": 1e-8, "fatol": 1e-8}, [(-1.0, 1.0), (-1.0, 1.0)]),
    ("rosenbrock2_bounded_reflect", "rosenbrock2", [0.96, 0.5],
     {"xatol": 1e-8, "fatol": 1e-8}, [(-2.0, 1.0), (-2.0, 2.0)]),
]


def nelder_mead_case(name, function_name, start, options, bounds):
    function = FUNCTIONS[function_name]
    trace = []

    def cost(x):
        value, _ = function([float(v) for v in x])
        trace.append({"x": [float(v) for v in x], "value": value})
        return value

    scipy_bounds = None
    if bounds is not None:
        scipy_bounds = Bounds(np.array([lo for lo, _ in bounds]), np.array([hi for _, hi in bounds]))
    real_np = scipy_optimize_module.np
    scipy_optimize_module.np = tie_checking_numpy()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = minimize(cost, np.array(start), method="Nelder-Mead",
                              bounds=scipy_bounds, options=dict(options))
    except TieError as e:
        sys.exit(f"{name}: {e}")
    finally:
        scipy_optimize_module.np = real_np
    sim, fsim = result.final_simplex
    if len(trace) != result.nfev:
        sys.exit(f"{name}: trace has {len(trace)} evaluations, nfev = {result.nfev}")
    print(f"  {name}: nit {result.nit}, nfev {result.nfev}, status {result.status}")
    return {
        "name": name,
        "function": function_name,
        "start": start,
        "options": options,
        "bounds": bounds,
        "evaluations": trace,
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "status": int(result.status),
        "x": [float(v) for v in result.x],
        "fun": float(result.fun),
        "final_simplex": [[float(v) for v in row] for row in sim],
        "final_values": [float(v) for v in fsim],
    }


def write_nelder_mead():
    print("Nelder-Mead:")
    cases = [nelder_mead_case(*case) for case in NM_CASES]
    payload = {
        "generator": GENERATOR,
        "note": "evaluations are in call order; nit counts from 1 as SciPy does "
                "(Q-Core's iterations = nit - 1); status 0 = tolerance, 2 = maxiter",
        "cases": cases,
    }
    OUT_NM.parent.mkdir(parents=True, exist_ok=True)
    OUT_NM.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {OUT_NM}")


# ---------------------------------------------------------------------------
# Strong-Wolfe line search


def norm2(v):
    return math.sqrt(sum(a * a for a in v))


def steepest(function, x, scale_to_unit):
    _, g = function(x)
    d = [-v for v in g]
    if scale_to_unit:
        t = min(1.0, 1.0 / norm2(g))
        d = [t * v for v in d]
    return d


# name, function, point, direction ("steepest", "steepest_unit" or explicit)
WOLFE_CASES = [
    ("rosenbrock2_steepest", "rosenbrock2", [-1.2, 1.0], "steepest"),
    ("rosenbrock2_steepest_unit", "rosenbrock2", [-1.2, 1.0], "steepest_unit"),
    ("rosenbrock2_steepest_unit_far", "rosenbrock2", [0.0, 2.0], "steepest_unit"),
    # An ascent direction: the zoom halves toward 0 and gives up after 10 steps.
    ("rosenbrock2_ascent_zoom_exhausted", "rosenbrock2", [-1.2, 1.0], [0.05, -0.2]),
    ("quadratic2_newton", "quadratic2", [0.0, 0.0], "newton"),
    ("quadratic2_short", "quadratic2", [0.0, 0.0], "newton_hundredth"),
    ("quadratic2_long", "quadratic2", [0.0, 0.0], "newton_times_3"),
    ("quadratic4_steepest", "quadratic4", [0.3, 0.2, -0.4, 1.0], "steepest"),
    ("linear1_no_curvature", "linear1", [0.0], [1.0]),
]


def quadratic2_newton(x):
    # Hessian [[2, 1], [1, 8]], inverse [[8, -1], [-1, 2]] / 15.
    _, g = quadratic2(x)
    return [-(8.0 * g[0] - g[1]) / 15.0, -(-g[0] + 2.0 * g[1]) / 15.0]


def direction_for(function_name, x, spec):
    function = FUNCTIONS[function_name]
    if spec == "steepest":
        return steepest(function, x, False)
    if spec == "steepest_unit":
        return steepest(function, x, True)
    if spec == "newton":
        return quadratic2_newton(x)
    if spec == "newton_hundredth":
        return [0.01 * v for v in quadratic2_newton(x)]
    if spec == "newton_times_3":
        return [3.0 * v for v in quadratic2_newton(x)]
    return list(spec)


def dot(a, b):
    total = 0.0
    for u, v in zip(a, b):
        total = total + u * v
    return total


def wolfe_case(name, function_name, x, spec):
    function = FUNCTIONS[function_name]
    d = direction_for(function_name, x, spec)
    f0, g0 = function(x)
    phi_calls = []
    derphi_calls = []

    def point(alpha):
        return [xi + alpha * di for xi, di in zip(x, d)]

    def phi(alpha):
        value, _ = function(point(alpha))
        phi_calls.append({"alpha": float(alpha), "value": value})
        return value

    def derphi(alpha):
        _, g = function(point(alpha))
        slope = dot(g, d)
        derphi_calls.append({"alpha": float(alpha), "slope": slope})
        return slope

    derphi0 = dot(g0, d)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        alpha_star, phi_star, _, derphi_star = scalar_search_wolfe2(
            phi, derphi, phi0=f0, old_phi0=None, derphi0=derphi0,
            c1=1e-4, c2=0.9, amax=None, maxiter=10)
    converged = derphi_star is not None
    print(f"  {name}: alpha {alpha_star}, phi calls {len(phi_calls)}, "
          f"derphi calls {len(derphi_calls)}, converged {converged}")
    return {
        "name": name,
        "function": function_name,
        "x": x,
        "direction": d,
        "value0": f0,
        "slope0": derphi0,
        "phi_calls": phi_calls,
        "derphi_calls": derphi_calls,
        "alpha_star": None if alpha_star is None else float(alpha_star),
        "value_star": None if phi_star is None else float(phi_star),
        "converged": converged,
        "warnings": [str(w.message) for w in caught],
    }


def write_wolfe():
    print("Strong Wolfe:")
    cases = [wolfe_case(*case) for case in WOLFE_CASES]
    payload = {
        "generator": GENERATOR,
        "note": "scalar_search_wolfe2(phi, derphi, phi0, old_phi0=None, derphi0, c1=1e-4, "
                "c2=0.9, amax=None, maxiter=10), the search line_search_wolfe2 runs on "
                "phi(alpha) = f(x + alpha*d); converged is false when SciPy returns no "
                "derivative at its step (no step met both conditions)",
        "cases": cases,
    }
    OUT_WOLFE.parent.mkdir(parents=True, exist_ok=True)
    OUT_WOLFE.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {OUT_WOLFE}")


# ---------------------------------------------------------------------------
# M25: Newton-CG, trust-ncg, L-BFGS-B and dcsrch (`docs/newton-cg-lbfgsb.md`, D6)
#
# Cost functions with exact, symmetric Hessians. Each returns (value, gradient,
# hessian) with the Hessian as row-major nested lists; the Rust tests write the same
# expressions in the same order.


def quadratic2_h(x):
    value, gradient = quadratic2(x)
    return value, gradient, [[2.0, 1.0], [1.0, 8.0]]


def quadratic4_h(x):
    value, gradient = quadratic4(x)
    c = (1.0, 2.0, 5.0, 10.0)
    hessian = [[2.0 * c[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    return value, gradient, hessian


def rosenbrock2_h(x):
    value, gradient = rosenbrock2(x)
    h00 = 1200.0 * (x[0] * x[0]) - 400.0 * x[1] + 2.0
    h01 = -400.0 * x[0]
    return value, gradient, [[h00, h01], [h01, 200.0]]


def saddle2_h(x):
    """x0² − x1² + x1⁴: a saddle at the origin, minima at (0, ±1/√2)."""
    a = x[0]
    b = x[1]
    b2 = b * b
    value = a * a - b2 + b2 * b2
    gradient = [2.0 * a, -2.0 * b + 4.0 * (b2 * b)]
    return value, gradient, [[2.0, 0.0], [0.0, -2.0 + 12.0 * b2]]


def coupled4_h(x):
    """½ xᵀAx − bᵀx with a dense A (P = 4), so pairs are dropped at memory 2."""
    a = ((4.0, 1.0, 0.5, 0.0), (1.0, 3.0, 0.25, 0.5), (0.5, 0.25, 2.0, 0.75),
         (0.0, 0.5, 0.75, 5.0))
    b = (1.0, -2.0, 0.5, 3.0)
    ax = []
    for i in range(4):
        s = 0.0
        for j in range(4):
            s = s + a[i][j] * x[j]
        ax.append(s)
    value = 0.0
    for i in range(4):
        value = value + x[i] * (0.5 * ax[i] - b[i])
    gradient = [ax[i] - b[i] for i in range(4)]
    return value, gradient, [list(row) for row in a]


def concave2_h(x):
    """−x0² + x1² + 0.5·x0 + 0.3·x1: concave in x0, so on a box L-BFGS-B accepts a step
    at stpmax with sᵀy ≤ 0 and skips that pair."""
    a = x[0]
    b = x[1]
    value = -(a * a) + b * b + 0.5 * a + 0.3 * b
    gradient = [-2.0 * a + 0.5, 2.0 * b + 0.3]
    return value, gradient, [[-2.0, 0.0], [0.0, 2.0]]


FUNCTIONS_H = {
    "quadratic2": quadratic2_h,
    "quadratic4": quadratic4_h,
    "rosenbrock2": rosenbrock2_h,
    "saddle2": saddle2_h,
    "coupled4": coupled4_h,
    "concave2": concave2_h,
}

MARGIN = 1e-9
EPS = 2.220446049250313e-16
# A case is kept only if a re-trace with sequential sums (the arithmetic of Q-Core's
# Rust port) stays within this relative distance of SciPy's iterates: D6's tolerance.
# Long Rosenbrock runs drift further (NumPy and BLAS sum in other orders, and the
# function amplifies the difference), so their cases stop early.
RETRACE_LIMIT = 1e-12


class MarginError(RuntimeError):
    pass


def check_margin(case, what, lhs, rhs):
    """Fail when lhs and rhs of one of SciPy's branch tests lie within MARGIN
    (relative), so a rounding difference could flip the decision."""
    if lhs == 0.0 and rhs == 0.0:
        return  # an exact zero (a gradient that vanishes exactly) is no rounding
    scale = max(abs(lhs), abs(rhs), 1e-300)
    if abs(lhs - rhs) <= MARGIN * scale:
        raise MarginError(f"{case}: {what} is within {MARGIN:g} of its threshold "
                          f"({lhs!r} vs {rhs!r})")


def check_decrease(case, f0, value, decrease):
    """The sufficient-decrease test value ≤ f0 + decrease, compared on the change
    value − f0 against decrease, with a floor for the rounding of the two values."""
    lhs = value - f0
    floor = 1e3 * EPS * max(abs(f0), abs(value))
    if abs(lhs - decrease) <= MARGIN * max(abs(lhs), abs(decrease)) + floor:
        raise MarginError(f"{case}: sufficient decrease is within {MARGIN:g} of its "
                          f"threshold (change {lhs!r} vs {decrease!r})")


def floats(v):
    return [float(a) for a in v]


def matvec(h, v):
    """H v from the lower triangle, rows summed in index order (D2)."""
    n = len(v)
    out = []
    for i in range(n):
        s = 0.0
        for j in range(n):
            s = s + (h[i][j] if j <= i else h[j][i]) * v[j]
        out.append(s)
    return out


class Recorder:
    """Wraps a cost with Hessian into SciPy's fun, jac and hess, recording every call
    in order, and the iterates through the callback."""

    def __init__(self, function):
        self.function = function
        self.calls = []
        self.iterates = []

    def fun(self, x):
        x = floats(x)
        value, _, _ = self.function(x)
        self.calls.append({"kind": "fun", "x": x, "value": value})
        return value

    def jac(self, x):
        x = floats(x)
        _, gradient, _ = self.function(x)
        self.calls.append({"kind": "jac", "x": x, "gradient": gradient})
        return np.array(gradient)

    def hess(self, x):
        x = floats(x)
        _, _, hessian = self.function(x)
        self.calls.append({"kind": "hess", "x": x})
        return np.array(hessian)

    def callback(self, intermediate_result):
        self.iterates.append({"x": floats(intermediate_result.x),
                              "value": float(intermediate_result.fun)})


def result_record(result):
    record = {
        "x": floats(result.x),
        "fun": float(result.fun),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "status": int(result.status),
        "message": str(result.message),
    }
    for key in ("njev", "nhev"):
        if key in result:
            record[key] = int(result[key])
    return record


# --- trust-ncg ---------------------------------------------------------------


def steihaug_margins(case, g, h, radius):
    """Re-trace CGSteihaugSubproblem.solve with sequential sums, checking each branch
    test's margin. Returns the step and whether it hit the boundary."""
    n = len(g)
    jac_mag = norm2(g)
    tolerance = min(0.5, math.sqrt(jac_mag)) * jac_mag
    if jac_mag < tolerance:
        return [0.0] * n, False
    z = [0.0] * n
    r = list(g)
    d = [-v for v in r]

    def model(p):
        hp = matvec(h, p)
        return dot(g, p) + 0.5 * dot(p, hp)

    def intersections(z, d):
        a = dot(d, d)
        b = 2.0 * dot(z, d)
        c = dot(z, z) - radius * radius
        sqrt_discriminant = math.sqrt(b * b - 4.0 * a * c)
        aux = b + math.copysign(sqrt_discriminant, b)
        return sorted([-aux / (2.0 * a), -2.0 * c / aux])

    while True:
        bd = matvec(h, d)
        dbd = dot(d, bd)
        check_margin(case, "Steihaug curvature dᵀHd ≤ 0", dbd, 0.0)
        if dbd <= 0:
            ta, tb = intersections(z, d)
            pa = [zi + ta * di for zi, di in zip(z, d)]
            pb = [zi + tb * di for zi, di in zip(z, d)]
            check_margin(case, "Steihaug boundary choice", model(pa), model(pb))
            return (pa if model(pa) < model(pb) else pb), True
        r_squared = dot(r, r)
        alpha = r_squared / dbd
        z_next = [zi + alpha * di for zi, di in zip(z, d)]
        check_margin(case, "Steihaug boundary test", norm2(z_next), radius)
        if norm2(z_next) >= radius:
            _, tb = intersections(z, d)
            return [zi + tb * di for zi, di in zip(z, d)], True
        r_next = [ri + alpha * bi for ri, bi in zip(r, bd)]
        r_next_squared = dot(r_next, r_next)
        check_margin(case, "Steihaug residual test", math.sqrt(r_next_squared), tolerance)
        if math.sqrt(r_next_squared) < tolerance:
            return z_next, False
        beta_next = r_next_squared / r_squared
        d = [-ri + beta_next * di for ri, di in zip(r_next, d)]
        z = z_next
        r = r_next


def trust_ncg_margins(case, function, start, options, iterates):
    """Follow SciPy's outer loop along its own iterates and check the margins of the
    gradient, predicted-reduction, ρ and radius tests."""
    eta = options.get("eta", 0.15)
    gtol = options.get("gtol", 1e-4)
    radius = options.get("initial_trust_radius", 1.0)
    max_radius = options.get("max_trust_radius", 1000.0)
    x = list(start)
    f, g, h = function(x)
    check_margin(case, "gradient test", norm2(g), gtol)
    worst = 0.0
    capped = False
    for step in iterates:
        p, hits_boundary = steihaug_margins(case, g, h, radius)
        predicted = f + (dot(g, p) + 0.5 * dot(p, matvec(h, p)))
        proposed = [xi + pi for xi, pi in zip(x, p)]
        f_new, g_new, h_new = function(proposed)
        actual_reduction = f - f_new
        predicted_reduction = f - predicted
        check_margin(case, "predicted reduction ≤ 0", predicted_reduction, 0.0)
        rho = actual_reduction / predicted_reduction
        check_margin(case, "ρ < 0.25", rho, 0.25)
        check_margin(case, "ρ > 0.75", rho, 0.75)
        check_margin(case, "ρ > eta", rho, eta)
        if rho < 0.25:
            radius = radius * 0.25
        elif rho > 0.75 and hits_boundary:
            radius = min(2.0 * radius, max_radius)
            capped = capped or radius == max_radius
        if rho > eta:
            x, f, g, h = proposed, f_new, g_new, h_new
        deviation = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(x, step["x"]))
        worst = max(worst, deviation)
        if deviation > RETRACE_LIMIT:
            raise MarginError(f"{case}: the re-trace left SciPy's path at {step['x']}")
        check_margin(case, "gradient test", norm2(g), gtol)
    return worst, capped


# name, function, start, options (SciPy names)
TRUST_NCG_CASES = [
    ("quadratic2", "quadratic2", [0.0, 0.5], {"gtol": 1e-10}),
    ("quadratic4", "quadratic4", [0.3, 0.2, -0.4, 1.0], {"gtol": 1e-10}),
    ("rosenbrock2", "rosenbrock2", [-1.2, 1.0], {"gtol": 1e-8}),
    ("saddle2", "saddle2", [0.5, 0.01], {"gtol": 1e-8}),
    ("rosenbrock2_small_max_radius", "rosenbrock2", [-1.2, 1.0],
     {"gtol": 1e-8, "initial_trust_radius": 0.1, "max_trust_radius": 0.15, "maxiter": 22}),
    ("rosenbrock2_iteration_limit", "rosenbrock2", [-1.2, 1.0], {"gtol": 1e-8, "maxiter": 8}),
]


def trust_ncg_case(name, function_name, start, options):
    function = FUNCTIONS_H[function_name]
    rec = Recorder(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(rec.fun, np.array(start), jac=rec.jac, hess=rec.hess,
                          method="trust-ncg", options=dict(options), callback=rec.callback)
    try:
        worst, capped = trust_ncg_margins(name, function, start, options, rec.iterates)
    except MarginError as e:
        sys.exit(str(e))
    print(f"  {name}: nit {result.nit}, nfev {result.nfev}, status {result.status}, "
          f"re-trace deviation {worst:.1e}, radius reached max_radius {capped}")
    return {"name": name, "function": function_name, "start": start, "options": options,
            "calls": rec.calls, "iterates": rec.iterates, "retrace_deviation": worst,
            "radius_reached_max": capped, "result": result_record(result)}


# --- Newton-CG ---------------------------------------------------------------


def newton_cg_margins(case, g, h, cg_maxiter):
    """Re-trace the truncated CG of _minimize_newtoncg, checking each branch test's
    margin. Returns the direction."""
    n = len(g)
    b = [-v for v in g]
    maggrad = sum(abs(v) for v in b)
    eta = min(0.5, math.sqrt(maggrad))
    termcond = eta * maggrad
    xsupi = [0.0] * n
    ri = list(g)
    psupi = [-v for v in ri]
    i = 0
    dri0 = dot(ri, ri)
    for _ in range(cg_maxiter):
        resid = sum(abs(v) for v in ri)
        check_margin(case, "CG residual test", resid, termcond)
        if resid <= termcond:
            break
        ap = matvec(h, psupi)
        curv = dot(psupi, ap)
        check_margin(case, "CG curvature sign", curv, 0.0)
        if 0 <= curv <= 3 * np.finfo(np.float64).eps:
            break
        if curv < 0:
            if i > 0:
                break
            xsupi = [dri0 / (-curv) * v for v in b]
            break
        alphai = dri0 / curv
        xsupi = [xs + alphai * p for xs, p in zip(xsupi, psupi)]
        ri = [r + alphai * a for r, a in zip(ri, ap)]
        dri1 = dot(ri, ri)
        betai = dri1 / dri0
        psupi = [-r + betai * p for r, p in zip(ri, psupi)]
        i += 1
        dri0 = dri1
    else:
        raise MarginError(f"{case}: CG ran out of iterations")
    return xsupi


# name, function, start, options (SciPy names)
NEWTON_CG_CASES = [
    ("quadratic2", "quadratic2", [0.0, 0.5], {"xtol": 1e-10}),
    ("quadratic4", "quadratic4", [0.3, 0.2, -0.4, 1.0], {"xtol": 1e-10}),
    ("rosenbrock2_first_40", "rosenbrock2", [-1.2, 1.0], {"xtol": 1e-10, "maxiter": 40}),
    ("saddle2", "saddle2", [0.5, 0.01], {"xtol": 1e-10}),
    # The first CG step meets negative curvature, and dcsrch reaches amax = 50 still
    # descending, so line_search_wolfe2 takes the step.
    ("saddle2_wolfe2_fallback", "saddle2", [0.0, 0.01], {"xtol": 1e-10}),
    ("quadratic4_default_xtol", "quadratic4", [0.3, 0.2, -0.4, 1.0], {}),
]


def newton_cg_case(name, function_name, start, options):
    function = FUNCTIONS_H[function_name]
    rec = Recorder(function)
    searches = []
    real1 = scipy_optimize_module.line_search_wolfe1
    real2 = scipy_optimize_module.line_search_wolfe2

    def wolfe1(*args, **kwargs):
        ret = real1(*args, **kwargs)
        searches.append({"search": "wolfe1", "alpha": None if ret[0] is None else float(ret[0])})
        return ret

    def wolfe2(*args, **kwargs):
        ret = real2(*args, **kwargs)
        searches.append({"search": "wolfe2", "alpha": None if ret[0] is None else float(ret[0])})
        return ret

    scipy_optimize_module.line_search_wolfe1 = wolfe1
    scipy_optimize_module.line_search_wolfe2 = wolfe2
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(rec.fun, np.array(start), jac=rec.jac, hess=rec.hess,
                              method="Newton-CG", options=dict(options), callback=rec.callback)
    finally:
        scipy_optimize_module.line_search_wolfe1 = real1
        scipy_optimize_module.line_search_wolfe2 = real2
    try:
        worst = newton_cg_retrace(name, function, start, options, rec.iterates)
    except MarginError as e:
        sys.exit(str(e))
    fallbacks = sum(s["search"] == "wolfe2" for s in searches)
    print(f"  {name}: nit {result.nit}, nfev {result.nfev}, status {result.status}, "
          f"wolfe2 fallbacks {fallbacks}, re-trace deviation {worst:.1e}")
    return {"name": name, "function": function_name, "start": start, "options": options,
            "calls": rec.calls, "iterates": rec.iterates, "searches": searches,
            "retrace_deviation": worst, "result": result_record(result)}


def newton_cg_retrace(case, function, start, options, scipy_iterates):
    """Run _minimize_newtoncg's loop with sequential sums: the CG above, then SciPy's
    scalar line searches (scalar_search_wolfe1, then scalar_search_wolfe2) on φ and φ'
    computed here. Returns the largest relative deviation from SciPy's iterates."""
    n = len(start)
    xtol = n * options.get("xtol", 1e-5)
    maxiter = options.get("maxiter", 200 * n)
    x = list(start)
    old_fval, _, _ = function(x)
    old_old_fval = None
    update_l1norm = float("inf")
    k = 0
    worst = 0.0
    while update_l1norm > xtol and k < maxiter:
        _, g, h = function(x)
        p = newton_cg_margins(case, g, h, 20 * n)

        def phi(alpha, x=x, p=p):
            value, _, _ = function([xi + alpha * pi for xi, pi in zip(x, p)])
            return value

        def derphi(alpha, x=x, p=p):
            _, gradient, _ = function([xi + alpha * pi for xi, pi in zip(x, p)])
            return dot(gradient, p)

        derphi0 = dot(g, p)
        phi0 = old_fval
        alpha, fval, _ = scalar_search_wolfe1(phi, derphi, phi0, old_old_fval, derphi0,
                                              c1=1e-4, c2=0.9, amax=50, amin=1e-8,
                                              xtol=1e-14)
        if alpha is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                alpha, fval, _, slope = scalar_search_wolfe2(
                    phi, derphi, phi0, old_old_fval, derphi0, 1e-4, 0.9, None, None,
                    maxiter=10)
            if slope is None:
                break
        old_old_fval, old_fval = phi0, fval
        update = [alpha * pi for pi in p]
        x = [xi + ui for xi, ui in zip(x, update)]
        if k >= len(scipy_iterates):
            raise MarginError(f"{case}: the re-trace takes more iterations than SciPy")
        reference = scipy_iterates[k]["x"]
        deviation = max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(x, reference))
        worst = max(worst, deviation)
        if deviation > RETRACE_LIMIT:
            raise MarginError(f"{case}: the re-trace left SciPy's path at {reference}")
        k += 1
        update_l1norm = sum(abs(u) for u in update)
    if k != len(scipy_iterates):
        raise MarginError(f"{case}: the re-trace took {k} iterations, SciPy "
                          f"{len(scipy_iterates)}")
    return worst


# --- L-BFGS-B ----------------------------------------------------------------


def lbfgsb_margins(case, function, start, bounds, options, rec):
    """What can be checked from outside the compiled code: the Wolfe tests of the line
    search (ftol = 1e-3, gtol = 0.9) at each evaluation after an iterate, distinct
    Cauchy breakpoints at each iterate, and the projected-gradient stop."""
    n = len(start)
    lower = [lo for lo, _ in bounds] if bounds else [-math.inf] * n
    upper = [hi for _, hi in bounds] if bounds else [math.inf] * n
    points = [list(start)] + [it["x"] for it in rec.iterates]
    evaluated = [c["x"] for c in rec.calls if c["kind"] == "fun"]
    for k in range(len(points) - 1):
        xk = points[k]
        fk, gk, _ = function(xk)
        # Cauchy breakpoints t_i along −g: distinct among the finite ones
        breakpoints = []
        for i in range(n):
            if gk[i] < 0.0 and upper[i] < math.inf:
                breakpoints.append((xk[i] - upper[i]) / gk[i])
            elif gk[i] > 0.0 and lower[i] > -math.inf:
                breakpoints.append((xk[i] - lower[i]) / gk[i])
        breakpoints = sorted(t for t in breakpoints if t > 0.0)
        for a, b in zip(breakpoints, breakpoints[1:]):
            check_margin(case, "equal Cauchy breakpoints", a, b)
        # trials between iterate k and k + 1
        start_index = evaluated.index(xk) if xk in evaluated else 0
        end_index = evaluated.index(points[k + 1])
        for trial in evaluated[start_index + 1:end_index + 1]:
            step = [t - x for t, x in zip(trial, xk)]
            ft, gt, _ = function(trial)
            check_decrease(case, fk, ft, 1e-3 * dot(gk, step))
            check_margin(case, "curvature", abs(dot(gt, step)), 0.9 * abs(dot(gk, step)))
    xf = points[-1]
    _, gf, _ = function(xf)
    projected = 0.0
    for i in range(n):
        gi = gf[i]
        if gi < 0.0:
            gi = max(xf[i] - upper[i], gi)
        else:
            gi = min(xf[i] - lower[i], gi)
        projected = max(projected, abs(gi))
    check_margin(case, "projected-gradient stop", projected, options.get("gtol", 1e-5))


# name, function, start, bounds as (lower, upper) pairs or None, options (SciPy names)
LBFGSB_CASES = [
    ("quadratic2_inside", "quadratic2", [0.0, 0.5], [(-3.0, 3.0), (-3.0, 3.0)],
     {"gtol": 1e-6}),
    ("quadratic2_face", "quadratic2", [0.0, 0.5], [(-3.0, 3.0), (-1.0, 3.0)],
     {"gtol": 1e-6}),
    ("quadratic2_corner", "quadratic2", [0.0, 0.5], [(-3.0, 0.5), (-1.0, 3.0)],
     {"gtol": 1e-6}),
    ("rosenbrock2_bound_active", "rosenbrock2", [-1.2, 1.0], [(-2.0, 0.8), (-2.0, 2.0)],
     {"gtol": 1e-6}),
    ("rosenbrock2_unbounded", "rosenbrock2", [-1.2, 1.0], None, {"gtol": 1e-6}),
    ("coupled4_memory2", "coupled4", [0.0, 0.0, 0.0, 0.0],
     [(-1.0, 1.0), (-1.0, 0.0), (-2.0, 2.0), (0.0, 0.5)], {"gtol": 1e-6, "maxcor": 2}),
    ("rosenbrock2_maxfun", "rosenbrock2", [-1.2, 1.0], None, {"gtol": 1e-6, "maxfun": 12}),
    # A pair with sᵀy ≤ 0 is skipped at iteration 4 while two pairs are kept (#413).
    ("concave2_pair_skipped", "concave2", [0.2, 0.1], [(-1.0, 1.0), (-1.0, 1.0)],
     {"gtol": 1e-6}),
]


def lbfgsb_case(name, function_name, start, bounds, options):
    function = FUNCTIONS_H[function_name]
    rec = Recorder(function)

    def fun_and_jac(x):
        x = floats(x)
        value, gradient, _ = function(x)
        rec.calls.append({"kind": "fun", "x": x, "value": value, "gradient": gradient})
        return value, np.array(gradient)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(fun_and_jac, np.array(start), jac=True, method="L-BFGS-B",
                          bounds=bounds, options=dict(options), callback=rec.callback)
    try:
        lbfgsb_margins(name, function, start, bounds, options, rec)
    except MarginError as e:
        sys.exit(str(e))
    if len(rec.calls) != result.nfev:
        sys.exit(f"{name}: recorded {len(rec.calls)} evaluations, nfev = {result.nfev}")
    print(f"  {name}: nit {result.nit}, nfev {result.nfev}, status {result.status}")
    return {"name": name, "function": function_name, "start": start, "bounds": bounds,
            "options": options, "calls": rec.calls, "iterates": rec.iterates,
            "result": result_record(result)}


# --- dcsrch ------------------------------------------------------------------


def dcsrch_phi(spec):
    """φ(α) and φ'(α) of the one-dimensional cases, as scalar expressions."""
    kind = spec["kind"]
    if kind == "quadratic":
        a = spec["min"]

        def phi(alpha):
            d = alpha - a
            return d * d, 2.0 * d
        return phi
    if kind == "linear":
        def phi(alpha):
            return -alpha, -1.0
        return phi
    if kind == "rosenbrock2_ray":
        x = spec["x"]
        d = steepest(rosenbrock2, x, True)
        spec["d"] = d

        def phi(alpha):
            p = [x[0] + alpha * d[0], x[1] + alpha * d[1]]
            value, gradient = rosenbrock2(p)
            return value, dot(gradient, d)
        return phi
    raise ValueError(kind)


# name, φ spec, alpha1, ftol, gtol, xtol, stpmin, stpmax
DCSRCH_CASES = [
    ("quadratic_first_trial", {"kind": "quadratic", "min": 1.0}, 1.0, 1e-4, 0.9, 1e-14, 1e-8, 50.0),
    ("quadratic_extrapolate", {"kind": "quadratic", "min": 10.0}, 1.0, 1e-4, 0.1, 1e-14, 1e-8, 50.0),
    ("quadratic_interpolate", {"kind": "quadratic", "min": 0.1}, 1.0, 1e-4, 0.1, 1e-14, 1e-8, 50.0),
    ("linear_stpmax", {"kind": "linear"}, 1.0, 1e-3, 0.9, 0.1, 0.0, 5.0),
    ("quadratic_extrapolate_lbfgsb", {"kind": "quadratic", "min": 10.0}, 1.0, 1e-3, 0.1, 0.1,
     0.0, 1e10),
    ("rosenbrock2_ray_lbfgsb", {"kind": "rosenbrock2_ray", "x": [0.0, 2.0]},
     1.0, 1e-3, 0.9, 0.1, 0.0, 1e10),
    ("rosenbrock2_ray_wolfe1", {"kind": "rosenbrock2_ray", "x": [-1.2, 1.0]},
     1.0, 1e-4, 0.9, 1e-14, 1e-8, 50.0),
]


def dcsrch_case(name, spec, alpha1, ftol, gtol, xtol, stpmin, stpmax):
    phi_of = dcsrch_phi(spec)
    calls = []

    def phi(alpha):
        value, _ = phi_of(float(alpha))
        calls.append({"kind": "phi", "alpha": float(alpha), "value": value})
        return value

    def derphi(alpha):
        _, slope = phi_of(float(alpha))
        calls.append({"kind": "derphi", "alpha": float(alpha), "slope": slope})
        return slope

    phi0, derphi0 = phi_of(0.0)
    search = DCSRCH(phi, derphi, ftol, gtol, xtol, stpmin, stpmax)
    stp, phi1, _, task = search(alpha1, phi0=phi0, derphi0=derphi0, maxiter=100)
    for call in calls:
        if call["kind"] == "phi":
            value, slope = phi_of(call["alpha"])
            check_decrease(name, phi0, value, ftol * call["alpha"] * derphi0)
            check_margin(name, "curvature", abs(slope), gtol * abs(derphi0))
    task = task.decode() if isinstance(task, bytes) else str(task)
    print(f"  {name}: stp {stp}, trials {sum(c['kind'] == 'phi' for c in calls)}, task {task}")
    return {"name": name, "phi": spec, "alpha1": alpha1, "ftol": ftol, "gtol": gtol,
            "xtol": xtol, "stpmin": stpmin, "stpmax": stpmax, "phi0": phi0,
            "derphi0": derphi0, "calls": calls,
            "stp": None if stp is None else float(stp),
            "phi_stp": float(phi1), "task": task}


def write_cases(label, path, cases, note):
    payload = {"generator": GENERATOR, "note": note, "cases": cases}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(cases)} {label} cases to {path}")


def write_m25():
    print("trust-ncg:")
    write_cases("trust-ncg", OUT_TRUST_NCG,
                [trust_ncg_case(*c) for c in TRUST_NCG_CASES],
                "minimize(method='trust-ncg') with separate fun, jac and hess; calls in "
                "order; iterates from the callback, one per iteration, rejected steps "
                "included; status 0 = gtol, 1 = maxiter, 2 = no predicted decrease")
    print("Newton-CG:")
    write_cases("Newton-CG", OUT_NEWTON_CG,
                [newton_cg_case(*c) for c in NEWTON_CG_CASES],
                "minimize(method='Newton-CG') with separate fun, jac and hess; calls in "
                "order; iterates from the callback; searches lists each line search "
                "(wolfe1 = dcsrch, wolfe2 = the fallback) with its step, None on failure")
    print("L-BFGS-B:")
    write_cases("L-BFGS-B", OUT_LBFGSB,
                [lbfgsb_case(*c) for c in LBFGSB_CASES],
                "minimize(method='L-BFGS-B', jac=True); every evaluation in order (value "
                "and gradient together); iterates from the callback")
    print("dcsrch:")
    write_cases("dcsrch", OUT_DCSRCH,
                [dcsrch_case(*c) for c in DCSRCH_CASES],
                "DCSRCH(phi, derphi, ftol, gtol, xtol, stpmin, stpmax)(alpha1, phi0, "
                "derphi0, maxiter=100); calls in order; stp None when the search fails")


# ---------------------------------------------------------------------------
# M29: COBYLA (`docs/cobyla-constraints.md`, D5)
#
# Costs and constraints return plain values; the Rust tests write the same expressions
# in the same order. A constraint holds when its value is ≥ 0.

COBYLA_SCIPY = "1.15.3"
RERUNS = 100
STABLE_TOLERANCE = 1e-10
FINAL_TOLERANCE = 1e-8


def coupled_quadratic4(x):
    """Σ_i (i + 1)·(x_i − (i + 1)/2)² + 0.5·x0·x3, summed in order of i."""
    value = 0.0
    for i in range(4):
        d = x[i] - 0.5 * (i + 1)
        value = value + (i + 1.0) * (d * d)
    return value + 0.5 * x[0] * x[3]


def distance2(x):
    """(x0 − 2)² + (x1 − 1)²."""
    a = x[0] - 2.0
    b = x[1] - 1.0
    return a * a + b * b


def product2(x):
    """x0·x1."""
    return x[0] * x[1]


COBYLA_FUNCTIONS = {
    "quadratic2": lambda x: quadratic2(x)[0],
    "coupled_quadratic4": coupled_quadratic4,
    "rosenbrock2": lambda x: rosenbrock2(x)[0],
    "distance2": distance2,
    "product2": product2,
}


def half_plane(x):
    """1 − x0 − x1."""
    return 1.0 - x[0] - x[1]


def unit_disc(x):
    """1 − (x0² + x1²)."""
    return 1.0 - (x[0] * x[0] + x[1] * x[1])


def disc_1_5(x):
    """1.5 − (x0² + x1²)."""
    return 1.5 - (x[0] * x[0] + x[1] * x[1])


def upper_half(x):
    """x1."""
    return x[1]


def minus_half_plane(x):
    """−(1 − x0 − x1): with half_plane, the equality x0 + x1 = 1."""
    return -half_plane(x)


CONSTRAINTS = {
    f.__name__: f for f in (half_plane, unit_disc, disc_1_5, upper_half, minus_half_plane)
}

# name, function, start, rhobeg, constraints, bounds as (lower, upper) pairs or None,
# maxiter. The first nine are the table of D5.
COBYLA_CASES = [
    ("quadratic2", "quadratic2", [0.3, -0.7], 0.5, [], None, 5000),
    ("coupled_quadratic4", "coupled_quadratic4", [0.3, -0.2, 0.9, 0.1], 0.5, [], None, 5000),
    ("rosenbrock2", "rosenbrock2", [-1.2, 1.0], 0.5, [], None, 5000),
    ("distance_half_plane", "distance2", [0.3, -0.2], 0.5, ["half_plane"], None, 5000),
    ("distance_disc", "distance2", [0.3, -0.2], 0.5, ["unit_disc"], None, 5000),
    ("distance_disc_infeasible_start", "distance2", [3.0, 2.6], 0.5, ["unit_disc"], None, 5000),
    ("product_disc_upper_half", "product2", [-0.4, 0.3], 0.4, ["unit_disc", "upper_half"], None,
     5000),
    ("distance_box", "distance2", [0.1, -0.2], 0.5, [], [(-0.25, 0.5), (None, 0.75)], 5000),
    ("rosenbrock2_disc", "rosenbrock2", [-0.7, 0.6], 0.5, ["disc_1_5"], None, 5000),
    ("rosenbrock2_disc_maxiter", "rosenbrock2", [-0.7, 0.6], 0.5, ["disc_1_5"], None, 40),
    ("distance_equality", "distance2", [0.3, -0.2], 0.5, ["half_plane", "minus_half_plane"],
     None, 5000),
]


def one_ulp(value, rng):
    """value, or one of its two neighbours."""
    step = rng.choice((-1, 0, 1))
    return value if step == 0 else math.nextafter(value, step * math.inf)


def cobyla_run(function, x0, constraints, bounds, options, rng=None):
    """One minimize call. Returns (result, evaluations). With rng, every value the cost
    and the constraints return is moved by at most one ulp."""
    scipy_bounds = None
    if bounds is not None:
        scipy_bounds = Bounds(np.array([-np.inf if lo is None else lo for lo, _ in bounds]),
                              np.array([np.inf if hi is None else hi for _, hi in bounds]))
    costs = []
    values = [[] for _ in constraints]

    def perturbed(value):
        value = float(value)
        return value if rng is None else one_ulp(value, rng)

    def cost(x):
        x = floats(x)
        value = float(function(x))
        costs.append((x, value))
        return perturbed(value)

    def wrap(g, seen):
        def constraint(x):
            x = floats(x)
            value = float(g(x))
            seen.append((x, value))
            return perturbed(value)
        return constraint

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = minimize(cost, np.array(x0), method="COBYLA", bounds=scipy_bounds,
                          constraints=[{"type": "ineq", "fun": wrap(g, seen)}
                                       for g, seen in zip(constraints, values)],
                          options=dict(options))
    # SciPy calls each constraint once at x0, for its length, before the run.
    values = [seen[1:] for seen in values]
    # SciPy caches the cost of a repeated point, which would leave a gap in the trace.
    if any(len(seen) != result.nfev for seen in values) or len(costs) != result.nfev:
        raise RuntimeError(f"{len(costs)} cost calls, nfev = {result.nfev}")
    if any(x != costs[k][0] for seen in values for k, (x, _) in enumerate(seen)):
        raise RuntimeError("a constraint was evaluated at another point than the cost")
    evaluations = [{"x": x, "value": value, "constraints": [seen[k][1] for seen in values]}
                   for k, (x, value) in enumerate(costs)]
    return result, evaluations


def distance_of(a, b):
    return max(abs(u - v) for u, v in zip(a, b))


def cobyla_case(name, function_name, start, rhobeg, constraint_names, bounds, maxiter):
    function = COBYLA_FUNCTIONS[function_name]
    constraints = [CONSTRAINTS[c] for c in constraint_names]
    options = {"rhobeg": rhobeg, "tol": 1e-4, "maxiter": maxiter, "catol": 2e-4}
    result, evaluations = cobyla_run(function, start, constraints, bounds, options)

    stable = len(evaluations)
    whole = True
    final_change = 0.0
    for seed in range(RERUNS):
        other, trace = cobyla_run(function, start, constraints, bounds, options,
                                  random.Random(seed))
        same = 0
        for a, b in zip(evaluations, trace):
            if distance_of(a["x"], b["x"]) > STABLE_TOLERANCE:
                break
            same += 1
        stable = min(stable, same)
        final_change = max(final_change, distance_of(floats(result.x), floats(other.x)))
        if (same < len(evaluations) or len(trace) != len(evaluations)
                or other.status != result.status):
            whole = False
    if whole and final_change > FINAL_TOLERANCE:
        sys.exit(f"{name}: every point is stable, but the final x moves by {final_change:.1e}")
    further = stable - (len(start) + 1)
    if not whole and further < 3:
        sys.exit(f"{name}: the prefix has {further} points after the initial simplex")
    print(f"  {name}: nfev {result.nfev}, status {result.status}, maxcv {result.maxcv:.1e}, "
          f"stable {stable}, {'whole run' if whole else 'prefix'}, "
          f"final x moves by {final_change:.1e}")
    return {
        "name": name,
        "function": function_name,
        "start": start,
        "constraints": constraint_names,
        "bounds": bounds,
        "options": options,
        "whole": whole,
        "stable": stable,
        "evaluations": evaluations[:stable],
        "x": floats(result.x),
        "fun": float(result.fun),
        "maxcv": float(result.maxcv),
        "status": int(result.status),
        "nfev": int(result.nfev),
    }


def write_cobyla():
    print("COBYLA:")
    if scipy.__version__ != COBYLA_SCIPY:
        sys.exit(f"cobyla.json needs SciPy {COBYLA_SCIPY}, found {scipy.__version__}")
    write_cases("COBYLA", OUT_COBYLA, [cobyla_case(*c) for c in COBYLA_CASES],
                "minimize(method='COBYLA'); evaluations are in call order, constraints "
                "listed by name (g(x) >= 0), the bounds' values not included; whole = all "
                "nfev evaluations are stored and stable, else only the first stable ones; "
                "status 1 = success, 2 = maxiter, 3 = rounding errors, 4 = violation "
                "above catol, 5 = NaN")


def main():
    write_nelder_mead()
    write_wolfe()
    write_m25()
    write_cobyla()


if __name__ == "__main__":
    main()
