"""Tests for the M24 Python API: `minimize(method="qng")`, `minimize(method="newton")`
and `metric_evaluation` (docs/natural-gradient-newton.md, D6). They mirror the Rust tests
of `qcore_rt::optimize::{Qng, Newton}`."""

import math
import unittest

import numpy as np
import qcore

START = [0.5, -0.5, 0.5, -0.5]
HAMILTONIAN = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]


def ansatz():
    c = qcore.Circuit(2)
    c.ry(qcore.Param(0), 0)
    c.ry(qcore.Param(1), 1)
    c.cx(0, 1)
    c.ry(qcore.Param(2), 0)
    c.ry(qcore.Param(3), 1)
    return c


def redundant():
    """Two angles on one qubit: the metric is singular."""
    c = qcore.Circuit(1)
    c.ry(qcore.Param(0), 0)
    c.ry(qcore.Param(1), 0)
    return c


def rosenbrock(x):
    a, b = x
    return (
        (1 - a) ** 2 + 100 * (b - a * a) ** 2,
        [-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)],
        np.array([[2 - 400 * (b - 3 * a * a), -400 * a], [-400 * a, 200.0]]),
    )


def saddle(x):
    """x^2 - y^2 + y^4: a saddle at the origin, minima at (0, ±1/√2)."""
    a, b = x
    return a * a - b * b + b**4, [2 * a, -2 * b + 4 * b**3], [[2.0, 0.0], [0.0, -2 + 12 * b * b]]


class MetricEvaluationTests(unittest.TestCase):
    def test_matches_gradient_and_metric_tensor(self):
        c = ansatz()
        value, gradient, metric = qcore.metric_evaluation(c, HAMILTONIAN, START)
        self.assertEqual((value, gradient), qcore.gradient(c, HAMILTONIAN, START))
        self.assertEqual(metric.dtype, np.float64)
        self.assertEqual(metric.shape, (4, 4))
        np.testing.assert_array_equal(metric, qcore.metric_tensor(c, START))


class QngTests(unittest.TestCase):
    def test_a_fixed_step_reproduces_the_natural_gradient_loop(self):
        c = ansatz()
        steps = 30
        x = list(START)
        values = []
        for _ in range(steps):
            value, _, direction = qcore.natural_gradient(c, HAMILTONIAN, x, 1e-3)
            values.append(value)
            x = [xi - 0.1 * d for xi, d in zip(x, direction)]
        values.append(qcore.gradient(c, HAMILTONIAN, x)[0])

        r = qcore.minimize(lambda p: qcore.metric_evaluation(c, HAMILTONIAN, p), START,
                           method="qng", learning_rate=0.1, regularization=1e-3,
                           max_iterations=steps, gradient_tolerance=0.0)
        self.assertEqual((r.reason, r.iterations, r.evaluations), ("max_iterations", steps, steps + 1))
        self.assertEqual(list(r.x), x)
        self.assertEqual([h[1] for h in r.history], values)

    def test_backtracking_descends_to_the_ground_energy(self):
        c = ansatz()
        # At a gradient of 1e-8 the energy is within rounding (1e-16) of the ground, where
        # no step can pass the Armijo test and the run may end on `max_iterations`
        # depending on the platform's libm; 1e-6 stops well above that floor.
        r = qcore.minimize(lambda p: qcore.metric_evaluation(c, HAMILTONIAN, p), START,
                           method="qng", learning_rate=0.5, backtracking=True,
                           gradient_tolerance=1e-6)
        self.assertTrue(r.converged, r.reason)
        self.assertAlmostEqual(r.value, -math.sqrt(2), delta=1e-6)
        values = [h[1] for h in r.history]
        self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))

    def test_a_redundant_parameter_needs_regularization(self):
        c = redundant()
        terms = [("Z", 1.0)]

        def fun(p):
            return qcore.metric_evaluation(c, terms, p)

        with self.assertRaisesRegex(ValueError, "not positive definite at pivot 1"):
            qcore.minimize(fun, [0.3, 0.4], method="qng", regularization=0.0)
        r = qcore.minimize(fun, [0.3, 0.4], method="qng", regularization=0.1)
        self.assertTrue(r.converged, r.reason)
        self.assertAlmostEqual(r.value, -1.0, delta=1e-6)


class NewtonTests(unittest.TestCase):
    def test_a_convex_quadratic_is_solved_in_one_step(self):
        a = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, -0.5], [0.5, -0.5, 2.0]])
        x_star = np.array([1.0, -2.0, 0.5])
        b = a @ x_star

        def fun(x):
            x = np.asarray(x)
            return 0.5 * x @ a @ x - b @ x, list(a @ x - b), a

        r = qcore.minimize(fun, [0.0, 0.0, 0.0], method="newton")
        self.assertEqual((r.reason, r.iterations, r.evaluations), ("gradient_tolerance", 1, 2))
        np.testing.assert_allclose(r.x, x_star, atol=1e-12)

    def test_rosenbrock(self):
        r = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton")
        self.assertTrue(r.converged, r.reason)
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)
        values = [h[1] for h in r.history]
        self.assertTrue(all(b < a for a, b in zip(values, values[1:])))

    def test_a_nested_list_hessian_and_an_indefinite_start(self):
        r = qcore.minimize(saddle, [0.5, 0.01], method="newton")
        self.assertTrue(r.converged, r.reason)
        np.testing.assert_allclose(r.x, [0.0, math.copysign(math.sqrt(0.5), r.x[1])], atol=1e-6)

    def test_vqe_on_the_exact_hessian(self):
        c = ansatz()
        r = qcore.minimize(lambda p: qcore.hessian(c, HAMILTONIAN, p), START, method="newton")
        self.assertTrue(r.converged, r.reason)
        self.assertAlmostEqual(r.value, -math.sqrt(2), delta=1e-6)

    def test_runs_are_reproducible(self):
        a = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton")
        b = qcore.minimize(rosenbrock, [-1.2, 1.0], method="newton")
        self.assertEqual((list(a.x), a.history), (list(b.x), b.history))


class ErrorTests(unittest.TestCase):
    def test_each_method_names_its_expected_return(self):
        pair = lambda x: (x[0] ** 2, [2 * x[0]])  # noqa: E731
        for method, matrix in [("qng", "metric"), ("newton", "hessian")]:
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, f"jac=True: fun must return \\(value, gradient, {matrix}\\)"):
                    qcore.minimize(pair, [1.0], method=method, jac=False)
                with self.assertRaisesRegex(ValueError, f"fun must return \\(value, gradient, {matrix}\\)"):
                    qcore.minimize(pair, [1.0], method=method)
                with self.assertRaisesRegex(ValueError, f"method \"{method}\" does not take `bounds`"):
                    qcore.minimize(pair, [1.0], method=method, bounds=[(-1.0, 1.0)])

    def test_matrix_shape_and_options(self):
        not_square = lambda x: (0.0, [0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # noqa: E731
        flat = lambda x: (0.0, [0.0, 0.0], [1.0, 0.0, 0.0, 1.0])  # noqa: E731
        too_big = lambda x: (1.0, [1.0, 1.0], np.eye(3))  # noqa: E731
        for method in ("qng", "newton"):
            with self.subTest(method=method):
                for fun in (not_square, flat):
                    with self.assertRaisesRegex(ValueError, r"a \(P, P\) array of numbers"):
                        qcore.minimize(fun, [1.0, 2.0], method=method)
                with self.assertRaisesRegex(ValueError, "has 9 entries, expected 4"):
                    qcore.minimize(too_big, [1.0, 2.0], method=method)
                with self.assertRaisesRegex(ValueError, "unknown option `lr`"):
                    qcore.minimize(rosenbrock, [1.0, 2.0], method=method, lr=0.1)
        with self.assertRaisesRegex(ValueError, "must be a bool"):
            qcore.minimize(rosenbrock, [1.0, 2.0], method="qng", backtracking="yes")
        with self.assertRaisesRegex(ValueError, "regularization"):
            qcore.minimize(rosenbrock, [1.0, 2.0], method="qng", regularization=-1.0)


if __name__ == "__main__":
    unittest.main()
