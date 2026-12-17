"""Tests for the M22 optimizer extensions through `qcore.minimize`.

They mirror the Rust tests `crates/qcore-rt/tests/optimize_{nelder_mead,bounds,wolfe,spsa}.rs`
(`docs/optimizer-extensions.md`, D8).
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np
import qcore

ROOT = Path(__file__).resolve().parents[3]
TOLERANCE = 1e-12


# --- the SciPy fixture's functions, in the Rust tests' arithmetic order -------------


def quadratic2(x):
    a = x[0] - 1.0
    b = x[1] + 2.0
    return a * a + 4.0 * (b * b) + x[0] * x[1]


def quadratic4(x):
    c = [1.0, 2.0, 5.0, 10.0]
    t = [1.0, -1.0, 0.5, 2.0]
    value = 0.0
    for i in range(4):
        d = x[i] - t[i]
        value += c[i] * (d * d)
    return value


def rosenbrock2(x):
    a = x[1] - x[0] * x[0]
    b = 1.0 - x[0]
    return 100.0 * (a * a) + b * b


def rosenbrock3(x):
    value = 0.0
    for i in range(2):
        a = x[i + 1] - x[i] * x[i]
        b = 1.0 - x[i]
        value += 100.0 * (a * a) + b * b
    return value


def outside_box2(x):
    a = x[0] - 2.0
    b = x[1] + 3.0
    return a * a + 3.0 * (b * b)


FUNCTIONS = {
    "quadratic2": quadratic2,
    "quadratic4": quadratic4,
    "rosenbrock2": rosenbrock2,
    "rosenbrock3": rosenbrock3,
    "outside_box2": outside_box2,
}


def rosenbrock_with_gradient(x):
    a, b = x
    value = (1.0 - a) ** 2 + 100.0 * (b - a * a) ** 2
    gradient = [-2.0 * (1.0 - a) - 400.0 * a * (b - a * a), 200.0 * (b - a * a)]
    return value, gradient


def shifted_quadratic(c, target, bounds, jac=True):
    """`Σ c_i (x_i − t_i)²` that fails the test if a point leaves `bounds`."""

    def fun(x):
        for v, (lo, hi) in zip(x, bounds):
            lo = -math.inf if lo is None else lo
            hi = math.inf if hi is None else hi
            if not lo <= v <= hi:
                raise AssertionError(f"{x} left the box {bounds}")
        value = sum(ci * (v - t) ** 2 for v, ci, t in zip(x, c, target))
        if not jac:
            return value
        return value, [2.0 * ci * (v - t) for v, ci, t in zip(x, c, target)]

    return fun


def half_quadratic(c, jac=True):
    def fun(x):
        value = 0.5 * sum(ci * v * v for ci, v in zip(c, x))
        return (value, [ci * v for ci, v in zip(c, x)]) if jac else value

    return fun


class NelderMeadTests(unittest.TestCase):
    """`method="nelder_mead"` against `fixtures/scipy/nelder_mead.json`."""

    @classmethod
    def setUpClass(cls):
        with open(ROOT / "fixtures" / "scipy" / "nelder_mead.json") as f:
            cls.cases = json.load(f)["cases"]

    @staticmethod
    def options(case):
        o = case["options"]
        out = {}
        for key in ("xatol", "fatol", "adaptive", "initial_simplex"):
            if key in o:
                out[key] = o[key]
        # SciPy's `nit` starts at 1: `maxiter = m` allows `m − 1` updates.
        if "maxiter" in o:
            out["max_iterations"] = o["maxiter"] - 1
        if "maxfev" in o:
            out["max_evaluations"] = o["maxfev"]
        if case["bounds"] is not None:
            out["bounds"] = [tuple(p) for p in case["bounds"]]
        return out

    def test_every_scipy_case_matches(self):
        self.assertEqual(len(self.cases), 11)
        for case in self.cases:
            with self.subTest(case=case["name"]):
                f = FUNCTIONS[case["function"]]
                trace = []

                def fun(x, f=f, trace=trace):
                    value = f(x)
                    trace.append((list(x), value))
                    return value

                r = qcore.minimize(fun, case["start"], method="nelder_mead",
                                   **self.options(case))
                expected = case["evaluations"]
                self.assertEqual(len(trace), len(expected))
                for (x, value), e in zip(trace, expected):
                    np.testing.assert_allclose(x, e["x"], rtol=0, atol=TOLERANCE)
                    self.assertLessEqual(abs(value - e["value"]), TOLERANCE)
                self.assertEqual(r.iterations, case["nit"] - 1)
                self.assertEqual(r.evaluations, case["nfev"])
                np.testing.assert_allclose(r.x, case["x"], rtol=0, atol=TOLERANCE)
                self.assertLessEqual(abs(r.value - case["fun"]), TOLERANCE)
                if case["status"] == 0:
                    self.assertEqual(r.reason, "simplex_tolerance")
                    self.assertTrue(r.converged)
                else:
                    self.assertEqual(r.reason, "max_iterations")
                    self.assertFalse(r.converged)
                self.assertTrue(all(h[2] is None for h in r.history))

    def test_adaptive_reaches_a_ten_dimensional_minimum(self):
        c = [1.0 + i for i in range(10)]
        target = [0.1 * (i - 4) for i in range(10)]

        def fun(x):
            return sum(ci * (v - t) ** 2 for ci, v, t in zip(c, x, target))

        r = qcore.minimize(fun, [0.0] * 10, method="nelder_mead", adaptive=True,
                           xatol=1e-10, fatol=1e-12, max_evaluations=200_000)
        np.testing.assert_allclose(r.x, target, rtol=0, atol=1e-4)

    def test_evaluation_limit_stops_before_passing_it(self):
        r = qcore.minimize(rosenbrock2, [-1.2, 1.0], method="nelder_mead",
                           max_evaluations=50)
        self.assertEqual(r.reason, "max_evaluations")
        self.assertFalse(r.converged)
        self.assertLessEqual(r.evaluations, 50)

    def test_jac_defaults_to_false(self):
        r = qcore.minimize(lambda x: (x[0] - 3.0) ** 2, [0.0], method="nelder_mead",
                           xatol=1e-10, fatol=1e-14)
        self.assertAlmostEqual(r.x[0], 3.0, delta=1e-8)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown option `gradient_tolerance`"):
            qcore.minimize(rosenbrock2, [0.0, 0.0], method="nelder_mead",
                           gradient_tolerance=1e-6)
        with self.assertRaisesRegex(ValueError, "`adaptive` must be a bool"):
            qcore.minimize(rosenbrock2, [0.0, 0.0], method="nelder_mead", adaptive="yes")
        with self.assertRaisesRegex(ValueError, "initial_simplex"):
            qcore.minimize(rosenbrock2, [0.0, 0.0], method="nelder_mead",
                           initial_simplex=[[0.0, 0.0], [1.0, 0.0]])


class BoundsTests(unittest.TestCase):
    """`bounds=` for gradient descent, Adam, SPSA and Nelder–Mead."""

    BOX = [(-1.0, 1.0), (-1.0, 1.0)]
    CASES = [
        ([1.0, 2.0], [1.5, 0.3], [1.0, 0.3]),    # minimum on a face
        ([1.0, 2.0], [1.5, -1.5], [1.0, -1.0]),  # minimum on a corner
    ]

    def test_face_and_corner(self):
        for c, target, expected in self.CASES:
            with self.subTest(target=target):
                r = qcore.minimize(shifted_quadratic(c, target, self.BOX), [0.0, 0.0],
                                   method="gradient_descent", learning_rate=0.1,
                                   momentum=0.5, max_iterations=2000,
                                   gradient_tolerance=1e-10, bounds=self.BOX)
                self.assertEqual(r.reason, "gradient_tolerance")
                np.testing.assert_allclose(r.x, expected, rtol=0, atol=1e-6)

                r = qcore.minimize(shifted_quadratic(c, target, self.BOX), [0.0, 0.0],
                                   method="adam", learning_rate=0.05, max_iterations=5000,
                                   gradient_tolerance=1e-10, bounds=self.BOX)
                self.assertEqual(r.reason, "gradient_tolerance")
                np.testing.assert_allclose(r.x, expected, rtol=0, atol=1e-6)

                r = qcore.minimize(shifted_quadratic(c, target, self.BOX, jac=False),
                                   [0.0, 0.0], method="spsa", a=0.4, c=0.02, big_a=5.0,
                                   alpha=1.0, max_iterations=20_000, seed=7,
                                   bounds=self.BOX)
                np.testing.assert_allclose(r.x, expected, rtol=0, atol=1e-3)

                r = qcore.minimize(shifted_quadratic(c, target, self.BOX, jac=False),
                                   [0.0, 0.0], method="nelder_mead", xatol=1e-10,
                                   fatol=1e-14, bounds=self.BOX)
                np.testing.assert_allclose(r.x, expected, rtol=0, atol=1e-6)

    def test_open_side_and_fixed_parameter(self):
        bounds = [(None, 1.0), (0.5, 0.5)]
        r = qcore.minimize(shifted_quadratic([1.0, 2.0], [-3.0, 4.0], bounds), [0.0, 0.5],
                           method="gradient_descent", learning_rate=0.1,
                           max_iterations=1000, gradient_tolerance=1e-10, bounds=bounds)
        self.assertEqual(r.reason, "gradient_tolerance")
        np.testing.assert_allclose(r.x, [-3.0, 0.5], rtol=0, atol=1e-6)

    def test_an_open_box_agrees_with_no_bounds(self):
        # Only a run without `bounds` is promised bit for bit (D8); an open box takes the
        # projected path, whose velocity is the clipped difference, so it agrees to
        # rounding.
        fun = shifted_quadratic([1.0, 2.0], [0.5, -0.25], [(None, None)] * 2)
        for method, options in [
            ("gradient_descent", {"learning_rate": 0.1, "momentum": 0.5}),
            ("adam", {"learning_rate": 0.05}),
        ]:
            with self.subTest(method=method):
                plain = qcore.minimize(fun, [0.0, 0.0], method=method, **options)
                boxed = qcore.minimize(fun, [0.0, 0.0], method=method,
                                       bounds=[(None, None)] * 2, **options)
                np.testing.assert_allclose(boxed.x, plain.x, rtol=0, atol=1e-12)
                self.assertEqual(boxed.iterations, plain.iterations)

    def test_errors(self):
        fun = half_quadratic([1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "does not take `bounds`"):
            qcore.minimize(fun, [0.0, 0.0], method="lbfgs", bounds=self.BOX)
        with self.assertRaisesRegex(ValueError, "lower .* > upper"):
            qcore.minimize(fun, [0.0, 0.0], method="adam", bounds=[(1.0, -1.0), (0.0, 1.0)])
        with self.assertRaisesRegex(ValueError, "pairs"):
            qcore.minimize(fun, [0.0, 0.0], method="adam", bounds=[1.0, 2.0])
        with self.assertRaises(ValueError):  # start outside the box (owner decision 5)
            qcore.minimize(fun, [2.0, 0.0], method="gradient_descent", bounds=self.BOX)
        with self.assertRaises(ValueError):  # one pair for two parameters
            qcore.minimize(fun, [0.0, 0.0], method="adam", bounds=[(-1.0, 1.0)])


class StrongWolfeTests(unittest.TestCase):
    """`line_search="strong_wolfe"` for L-BFGS."""

    def test_rosenbrock(self):
        r = qcore.minimize(rosenbrock_with_gradient, [-1.2, 1.0], method="lbfgs",
                           line_search="strong_wolfe")
        self.assertTrue(r.converged)
        self.assertEqual(r.reason, "gradient_tolerance")
        np.testing.assert_allclose(r.x, [1.0, 1.0], rtol=0, atol=1e-6)

    def test_armijo_is_the_default(self):
        default = qcore.minimize(rosenbrock_with_gradient, [-1.2, 1.0], method="lbfgs")
        armijo = qcore.minimize(rosenbrock_with_gradient, [-1.2, 1.0], method="lbfgs",
                                line_search="armijo")
        wolfe = qcore.minimize(rosenbrock_with_gradient, [-1.2, 1.0], method="lbfgs",
                               line_search="strong_wolfe")
        self.assertEqual(list(default.x), list(armijo.x))
        self.assertEqual(default.history, armijo.history)
        self.assertNotEqual(default.history, wolfe.history)

    def test_unknown_line_search(self):
        with self.assertRaisesRegex(ValueError, "`line_search` must be"):
            qcore.minimize(rosenbrock_with_gradient, [0.0, 0.0], method="lbfgs",
                           line_search="wolfe")


class SpsaExtensionTests(unittest.TestCase):
    """SPSA resampling and gain calibration."""

    def test_resampling_costs_two_evaluations_per_perturbation(self):
        fun = half_quadratic([1.0, 2.0, 3.0], jac=False)
        for r_ in (1, 4):
            with self.subTest(resamplings=r_):
                r = qcore.minimize(fun, [1.0, -1.0, 1.0], method="spsa",
                                   max_iterations=50, seed=3, resamplings=r_)
                self.assertEqual(r.evaluations, 2 * r_ * 50 + 1)

    def test_resampling_one_is_the_default(self):
        fun = half_quadratic([1.0, 2.0], jac=False)
        plain = qcore.minimize(fun, [1.0, -1.0], method="spsa", max_iterations=40, seed=9)
        one = qcore.minimize(fun, [1.0, -1.0], method="spsa", max_iterations=40, seed=9,
                             resamplings=1)
        self.assertEqual(list(plain.x), list(one.x))
        self.assertEqual(plain.history, one.history)

    def test_one_dimensional_calibration_sets_a_from_the_gradient(self):
        # In one dimension every calibration draw measures |g| = c·|x0| exactly, so the
        # calibrated run equals one with a = target·(A + 1)^α / |g| set by hand
        # (owner decision 4: calibration has its own stream and leaves the draws alone).
        c, x0, target, big_a, alpha = 3.0, 0.8, 0.05, 10.0, 0.602
        fun = half_quadratic([c], jac=False)
        steps = 5
        calibrated = qcore.minimize(fun, [x0], method="spsa", max_iterations=30, seed=2,
                                    calibration_steps=steps, target_magnitude=target,
                                    calibration_seed=11)
        a = target * (big_a + 1.0) ** alpha / (c * x0)
        by_hand = qcore.minimize(fun, [x0], method="spsa", max_iterations=30, seed=2, a=a)
        self.assertEqual(calibrated.evaluations, by_hand.evaluations + 2 * steps)
        np.testing.assert_allclose(calibrated.x, by_hand.x, rtol=0, atol=1e-12)
        self.assertEqual(len(calibrated.history), len(by_hand.history))

    def test_calibration_is_seeded(self):
        fun = half_quadratic([1.0, 4.0], jac=False)
        runs = [
            qcore.minimize(fun, [1.0, 1.0], method="spsa", max_iterations=20, seed=1,
                           calibration_steps=10, calibration_seed=s)
            for s in (5, 5, 6)
        ]
        self.assertEqual(list(runs[0].x), list(runs[1].x))
        self.assertNotEqual(list(runs[0].x), list(runs[2].x))

    def test_errors(self):
        fun = half_quadratic([1.0], jac=False)
        with self.assertRaisesRegex(ValueError, "needs `calibration_steps` > 0"):
            qcore.minimize(fun, [1.0], method="spsa", target_magnitude=0.2)
        with self.assertRaisesRegex(ValueError, "needs `calibration_steps` > 0"):
            qcore.minimize(fun, [1.0], method="spsa", calibration_seed=3)
        with self.assertRaises(ValueError):
            qcore.minimize(fun, [1.0], method="spsa", resamplings=0)


if __name__ == "__main__":
    unittest.main()
