"""Tests for the M23 second-order Python API: hessian, parameter_shift_hessian,
metric_tensor and natural_gradient (docs/variational-extensions.md, D1-D3, D8)."""

import math
import unittest

import numpy as np
import qcore


def rich_circuit():
    """Every parametric op kind, a parameter used several times, coefficients other than 1."""
    c = qcore.Circuit(3)
    c.h(0)
    c.ry(qcore.Param(0), 1)
    c.rx(qcore.Param(1) * -0.5, 2)
    c.cx(0, 1)
    c.rz(qcore.Param(0) * 2.0, 1)
    c.p(qcore.Param(2), 2)
    c.cp(qcore.Param(1), 1, 2)
    c.ry(qcore.Param(2), 0)
    c.cx(2, 0)
    return c


TERMS = [("ZZI", 0.8), ("IXY", -0.6), ("YIZ", 0.45), ("III", 0.3)]
VALUES = [0.41, -0.77, 1.13]


class HessianTests(unittest.TestCase):
    def test_ry_curvature_is_minus_cosine(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        for theta in (0.0, 0.6, -1.9):
            value, grad, h = qcore.hessian(c, [("Z", 1.0)], [theta])
            self.assertAlmostEqual(value, math.cos(theta), delta=1e-12)
            self.assertAlmostEqual(grad[0], -math.sin(theta), delta=1e-12)
            self.assertIsInstance(h, np.ndarray)
            self.assertEqual(h.shape, (1, 1))
            self.assertEqual(h.dtype, np.float64)
            self.assertAlmostEqual(h[0, 0], -math.cos(theta), delta=1e-12)

    def test_matches_gradient_and_finite_differences(self):
        c = rich_circuit()
        value, grad, h = qcore.hessian(c, TERMS, VALUES)
        self.assertEqual((value, grad), qcore.gradient(c, TERMS, VALUES))
        np.testing.assert_array_equal(h, h.T)
        step = 1e-5
        for a in range(3):
            plus, minus = list(VALUES), list(VALUES)
            plus[a] += step
            minus[a] -= step
            gp = np.array(qcore.gradient(c, TERMS, plus)[1])
            gm = np.array(qcore.gradient(c, TERMS, minus)[1])
            np.testing.assert_allclose(h[a], (gp - gm) / (2 * step), atol=1e-8)

    def test_shot_hessian_agrees_within_five_sigma_and_is_seeded(self):
        c = rich_circuit()
        exact = qcore.hessian(c, TERMS, VALUES)[2]
        est, se = qcore.parameter_shift_hessian(c, TERMS, VALUES, shots=20_000, seed=7)
        self.assertEqual(est.shape, (3, 3))
        self.assertTrue(np.all(se > 0))
        self.assertTrue(np.all(np.abs(est - exact) <= 5 * se))
        again, _ = qcore.parameter_shift_hessian(c, TERMS, VALUES, shots=20_000, seed=7)
        np.testing.assert_array_equal(est, again)

    def test_errors(self):
        c = qcore.Circuit(1, 1)
        c.ry(qcore.Param(0), 0)
        with self.assertRaises(ValueError):
            qcore.hessian(c, [("Z", 1.0)], [0.1, 0.2])
        c.measure(0, 0)
        with self.assertRaises(ValueError):
            qcore.hessian(c, [("Z", 1.0)], [0.1])
        with self.assertRaises(ValueError):
            qcore.parameter_shift_hessian(c, [("Z", 1.0)], [0.1], shots=10)


class MetricTests(unittest.TestCase):
    def test_ry_then_rz(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        c.rz(qcore.Param(1), 0)
        g = qcore.metric_tensor(c, [0.7, 0.2])
        self.assertEqual(g.shape, (2, 2))
        np.testing.assert_allclose(g, [[0.25, 0.0], [0.0, math.sin(0.7) ** 2 / 4]], atol=1e-12)

    def test_symmetric_and_positive_semidefinite(self):
        g = qcore.metric_tensor(rich_circuit(), VALUES)
        np.testing.assert_array_equal(g, g.T)
        self.assertGreater(np.linalg.eigvalsh(g).min(), -1e-12)

    def test_natural_gradient_solves_the_system(self):
        c = rich_circuit()
        eps = 0.05
        value, grad, direction = qcore.natural_gradient(c, TERMS, VALUES, eps)
        g = qcore.metric_tensor(c, VALUES)
        np.testing.assert_allclose((g + eps * np.eye(3)) @ direction, grad, atol=1e-12)
        self.assertEqual(value, qcore.gradient(c, TERMS, VALUES)[0])

    def test_redundant_parameter_needs_regularization(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        c.ry(qcore.Param(1), 0)
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            qcore.natural_gradient(c, [("Z", 1.0)], [0.3, 0.4], 0.0)
        qcore.natural_gradient(c, [("Z", 1.0)], [0.3, 0.4], 0.1)
        for bad in (-1e-3, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "regularization"):
                qcore.natural_gradient(c, [("Z", 1.0)], [0.3, 0.4], bad)


if __name__ == "__main__":
    unittest.main()
