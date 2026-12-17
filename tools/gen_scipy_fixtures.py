"""Generate SciPy reference data for Q-Core's M22 optimizer tests.

Design: `docs/optimizer-extensions.md` (#317), section D6. Writes:

- fixtures/scipy/nelder_mead.json — runs of scipy.optimize.minimize(method="Nelder-Mead")
  with every evaluated point and value in call order (recorded by wrapping the cost),
  the iteration and evaluation counts, the result and the final simplex;
- fixtures/scipy/wolfe.json — calls of SciPy's strong-Wolfe line search
  (scalar_search_wolfe2, the search line_search_wolfe2 runs) with every trial step
  length and value, the derivative calls, and the accepted step.

The cost functions are scalar Python expressions with explicit products (no `**`, no
NumPy reductions), written in the order Q-Core's Rust tests evaluate them, so both
sides compute the same values bit for bit and the runs' decisions agree.

NumPy's argsort is not stable, so the order of two vertices with equal values could
depend on NumPy's sort kernel. Q-Core sorts stably; the Nelder–Mead runs go through an
argsort that fails when NumPy's order differs from the stable one, and a case that meets
such a tie is an error, not a fixture.

Run: .venv-fixtures/bin/python -I tools/gen_scipy_fixtures.py
"""

import json
import math
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.optimize._optimize as scipy_optimize_module
from scipy.optimize import Bounds, minimize
from scipy.optimize._linesearch import scalar_search_wolfe2

ROOT = Path(__file__).resolve().parent.parent
OUT_NM = ROOT / "fixtures/scipy/nelder_mead.json"
OUT_WOLFE = ROOT / "fixtures/scipy/wolfe.json"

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


def main():
    write_nelder_mead()
    write_wolfe()


if __name__ == "__main__":
    main()
