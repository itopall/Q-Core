"""Tests for the M25 Python API: `minimize(method="newton_cg")`, `minimize(method="trust_ncg")`
and `minimize(method="lbfgs_b")` (docs/newton-cg-lbfgsb.md, D8). They mirror the Rust tests
of `qcore_rt::optimize::{NewtonCg, TrustNcg, LbfgsB}`."""

import math
import unittest

import numpy as np
import qcore

START = [0.5, -0.5, 0.5, -0.5]
HAMILTONIAN = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
HESSIAN_METHODS = ("newton_cg", "trust_ncg")


def ansatz():
    c = qcore.Circuit(2)
    c.ry(qcore.Param(0), 0)
    c.ry(qcore.Param(1), 1)
    c.cx(0, 1)
    c.ry(qcore.Param(2), 0)
    c.ry(qcore.Param(3), 1)
    return c


def rosenbrock(x):
    a, b = x
    return (
        (1 - a) ** 2 + 100 * (b - a * a) ** 2,
        [-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)],
        np.array([[2 - 400 * (b - 3 * a * a), -400 * a], [-400 * a, 200.0]]),
    )


def rosenbrock_pair(x):
    value, gradient, _ = rosenbrock(x)
    return value, gradient


def saddle(x):
    """x^2 - y^2 + y^4: a saddle at the origin, minima at (0, ±1/√2)."""
    a, b = x
    return a * a - b * b + b**4, [2 * a, -2 * b + 4 * b**3], [[2.0, 0.0], [0.0, -2 + 12 * b * b]]


def quadratic4(x):
    """Σ cᵢ (xᵢ − tᵢ)² with a diagonal Hessian (the Rust tests' `quadratic4`)."""
    c = [1.0, 2.0, 5.0, 10.0]
    t = [1.0, -1.0, 0.5, 2.0]
    d = [xi - ti for xi, ti in zip(x, t)]
    return (
        sum(ci * di * di for ci, di in zip(c, d)),
        [2 * ci * di for ci, di in zip(c, d)],
        np.diag([2 * ci for ci in c]),
    )


def quadratic2(x):
    """(x0 − 1)² + 4 (x1 + 2)² + x0 x1, minimum A⁻¹b = (32/15, −34/15)."""
    a, b = x[0] - 1.0, x[1] + 2.0
    return a * a + 4 * b * b + x[0] * x[1], [2 * a + x[1], 8 * b + x[0]], [[2.0, 1.0], [1.0, 8.0]]


class NewtonCgTests(unittest.TestCase):
    def test_one_step_when_the_gradient_is_an_eigenvector(self):
        # Only the last coordinate is off target, so the first CG step is the exact
        # Newton step and the unit line-search step lands on the minimum.
        r = qcore.minimize(quadratic4, [1.0, -1.0, 0.5, 2.5], method="newton_cg",
                           max_cg_iterations=4)
        self.assertEqual(r.history[1][0], 1)
        self.assertLess(abs(r.history[1][1]), 1e-12)
        np.testing.assert_allclose(r.x, [1.0, -1.0, 0.5, 2.0], atol=1e-12)

    def test_reaches_the_quadratic_minimum(self):
        for start in ([0.0, 0.5], [5.0, -7.0]):
            with self.subTest(start=start):
                r = qcore.minimize(quadratic2, start, method="newton_cg")
                self.assertTrue(r.converged, r.reason)
                np.testing.assert_allclose(r.x, [32 / 15, -34 / 15], atol=1e-8)

    def test_stops_on_the_step_tolerance(self):
        # With the gradient test off, SciPy's only test ends the run: ‖Δx‖₁ ≤ P · xtol.
        r = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton_cg", gradient_tolerance=0.0)
        self.assertEqual(r.reason, "step_tolerance")
        self.assertTrue(r.converged)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-4)

    def test_max_cg_iterations_none_is_the_default(self):
        a = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton_cg")
        b = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton_cg", max_cg_iterations=None)
        self.assertEqual((list(a.x), a.history), (list(b.x), b.history))


class TrustNcgTests(unittest.TestCase):
    def test_rosenbrock(self):
        r = qcore.minimize(rosenbrock, [-1.2, 1.0], method="trust_ncg", gradient_tolerance=1e-8)
        self.assertEqual(r.reason, "gradient_tolerance")
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)

    def test_no_step_leaves_the_largest_radius(self):
        points = []

        def fun(x):
            points.append(np.array(x))
            return rosenbrock(x)

        r = qcore.minimize(fun, [-1.2, 1.0], method="trust_ncg", initial_radius=0.05,
                           max_radius=0.1, max_iterations=50)
        self.assertEqual(r.evaluations, len(points))
        # Each trial starts at the iterate, an earlier evaluated point.
        for k in range(1, len(points)):
            nearest = min(np.linalg.norm(points[k] - p) for p in points[:k])
            self.assertLessEqual(nearest, 0.1 + 1e-12, k)


class SaddleTests(unittest.TestCase):
    def test_both_newton_cg_methods_leave_the_saddle(self):
        for method in HESSIAN_METHODS:
            with self.subTest(method=method):
                r = qcore.minimize(saddle, [0.5, 0.01], method=method, gradient_tolerance=1e-10)
                self.assertTrue(r.converged, r.reason)
                expected = [0.0, math.copysign(math.sqrt(0.5), r.x[1])]
                np.testing.assert_allclose(r.x, expected, atol=1e-6)


class LbfgsBTests(unittest.TestCase):
    BOX = [(-1.0, 2.0), (0.5, 3.0)]

    def bounded_quadratic(self, centre):
        """(x − c)ᵀ(x − c) with a cross term; fails at any point outside BOX."""

        def fun(x):
            for xi, (lo, hi) in zip(x, self.BOX):
                if not lo <= xi <= hi:
                    raise RuntimeError(f"evaluated outside the box: {x}")
            d0, d1 = x[0] - centre[0], x[1] - centre[1]
            return d0 * d0 + d1 * d1 + 0.5 * d0 * d1, [2 * d0 + 0.5 * d1, 2 * d1 + 0.5 * d0]

        return fun

    def test_reaches_the_minimum_inside_on_a_face_and_in_a_corner(self):
        # Inside the box, on the face x1 = 0.5 (the free x0 then minimises
        # d0² + 0.5·d0·d1 at d0 = −d1/4 = −0.375), and in the corner (2, 3).
        cases = [([0.5, 1.0], [0.5, 1.0]), ([0.0, -1.0], [-0.375, 0.5]), ([5.0, 6.0], [2.0, 3.0])]
        for centre, expected in cases:
            with self.subTest(centre=centre):
                r = qcore.minimize(self.bounded_quadratic(centre), [0.0, 2.0], method="lbfgs_b",
                                   bounds=self.BOX, gradient_tolerance=1e-12, value_tolerance=0.0)
                self.assertEqual(r.reason, "gradient_tolerance")
                np.testing.assert_allclose(r.x, expected, atol=1e-8)

    def test_an_open_side_and_unbounded_rosenbrock(self):
        r = qcore.minimize(rosenbrock_pair, [-1.2, 1.0], method="lbfgs_b",
                           bounds=[(None, 0.5), (None, None)])
        self.assertTrue(r.converged, r.reason)
        self.assertLessEqual(r.x[0], 0.5)
        np.testing.assert_allclose(r.x, [0.5, 0.25], atol=1e-4)
        r = qcore.minimize(rosenbrock_pair, [-1.2, 1.0], method="lbfgs_b",
                           gradient_tolerance=1e-8, value_tolerance=0.0)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)

    def test_stops_on_max_evaluations(self):
        r = qcore.minimize(rosenbrock_pair, [-1.2, 1.0], method="lbfgs_b", max_evaluations=5)
        self.assertEqual(r.reason, "max_evaluations")
        self.assertFalse(r.converged)
        self.assertGreater(r.evaluations, 5)

    def test_runs_are_reproducible(self):
        a = qcore.minimize(rosenbrock_pair, [0.0, 2.0], method="lbfgs_b", bounds=self.BOX)
        b = qcore.minimize(rosenbrock_pair, [0.0, 2.0], method="lbfgs_b", bounds=self.BOX)
        self.assertEqual((list(a.x), a.history), (list(b.x), b.history))


class VqeTests(unittest.TestCase):
    def test_each_method_reaches_the_ground_energy(self):
        c = ansatz()
        hessian = lambda p: qcore.hessian(c, HAMILTONIAN, p)  # noqa: E731
        gradient = lambda p: qcore.gradient(c, HAMILTONIAN, p)  # noqa: E731
        runs = {
            "newton_cg": qcore.minimize(hessian, START, method="newton_cg"),
            "trust_ncg": qcore.minimize(hessian, START, method="trust_ncg"),
            "lbfgs_b": qcore.minimize(gradient, START, method="lbfgs_b",
                                      bounds=[(-math.pi, math.pi)] * 4),
        }
        for method, r in runs.items():
            with self.subTest(method=method):
                self.assertTrue(r.converged, r.reason)
                self.assertAlmostEqual(r.value, -math.sqrt(2), delta=1e-6)


class ErrorTests(unittest.TestCase):
    def test_hessian_methods_want_a_triple_and_no_bounds(self):
        for method in HESSIAN_METHODS:
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, r"jac=True: fun must return \(value, gradient, hessian\)"):
                    qcore.minimize(rosenbrock, [1.0, 2.0], method=method, jac=False)
                with self.assertRaisesRegex(ValueError, r"fun must return \(value, gradient, hessian\)"):
                    qcore.minimize(rosenbrock_pair, [1.0, 2.0], method=method)
                with self.assertRaisesRegex(ValueError, f'method "{method}" does not take `bounds`'):
                    qcore.minimize(rosenbrock, [1.0, 2.0], method=method, bounds=[(-1.0, 1.0)] * 2)
                with self.assertRaisesRegex(ValueError, "unknown option `memory`"):
                    qcore.minimize(rosenbrock, [1.0, 2.0], method=method, memory=3)

    def test_lbfgs_b_wants_a_gradient_and_a_start_in_the_box(self):
        with self.assertRaisesRegex(ValueError, r'"lbfgs_b" needs jac=True: fun must return \(value, gradient\)'):
            qcore.minimize(lambda x: x[0] ** 2, [1.0], method="lbfgs_b", jac=False)
        with self.assertRaisesRegex(ValueError, r"with jac=True, fun must return \(value, gradient\)"):
            qcore.minimize(lambda x: x[0] ** 2, [1.0], method="lbfgs_b")
        with self.assertRaisesRegex(ValueError, "outside"):
            qcore.minimize(rosenbrock_pair, [3.0, 1.0], method="lbfgs_b", bounds=[(-1.0, 2.0)] * 2)
        with self.assertRaisesRegex(ValueError, "unknown option `line_search`"):
            qcore.minimize(rosenbrock_pair, [1.0, 2.0], method="lbfgs_b", line_search="armijo")

    def test_options_out_of_range(self):
        cases = [
            ("trust_ncg", rosenbrock, {"eta": 0.3}, r"eta must be in \[0, 0.25\)"),
            ("trust_ncg", rosenbrock, {"initial_radius": 2.0, "max_radius": 1.0},
             "initial_radius must be less than max_radius"),
            ("newton_cg", rosenbrock, {"armijo": 0.9, "curvature": 0.5}, "armijo|curvature|c1|c2"),
            ("newton_cg", rosenbrock, {"max_cg_iterations": 0}, "max_cg_iterations must be at least 1"),
            ("newton_cg", rosenbrock, {"max_cg_iterations": -1}, "must be a non-negative integer"),
            ("lbfgs_b", rosenbrock_pair, {"memory": 0}, "memory must be at least 1"),
        ]
        for method, fun, options, message in cases:
            with self.subTest(method=method, options=options):
                with self.assertRaisesRegex(ValueError, message):
                    qcore.minimize(fun, [1.0, 2.0], method=method, **options)

    def test_an_unknown_method_lists_the_new_ones(self):
        with self.assertRaisesRegex(ValueError, '"newton_cg", "trust_ncg" or "lbfgs_b"'):
            qcore.minimize(rosenbrock_pair, [1.0, 2.0], method="trust_exact")


if __name__ == "__main__":
    unittest.main()
