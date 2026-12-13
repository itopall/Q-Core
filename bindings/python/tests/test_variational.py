"""Tests for the M13 variational and time-evolution Python API."""

import math
import unittest

import numpy as np
import qcore


def eval_probabilities(circuit, num_eval):
    """Prepares target qubits in |1...1> via a Session, runs `circuit`, and returns
    the marginal probabilities over the evaluation qubits `0..num_eval`."""
    n = circuit.num_qubits
    s = qcore.Session(n)
    prep = qcore.Circuit(n)
    for q in range(num_eval, n):
        prep.x(q)
    s.apply(prep)
    s.apply(circuit)
    probs = s.probabilities()
    mask = (1 << num_eval) - 1
    out = np.zeros(1 << num_eval)
    for idx, p in enumerate(probs):
        out[idx & mask] += p
    return out


class GradientTests(unittest.TestCase):
    def test_gradient_ry_z_analytic(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        for theta in (0.0, 0.7, 1.9, -1.2):
            value, grad = qcore.gradient(c, [("Z", 1.0)], [theta])
            self.assertAlmostEqual(value, math.cos(theta), delta=1e-12)
            self.assertEqual(len(grad), 1)
            self.assertAlmostEqual(grad[0], -math.sin(theta), delta=1e-12)

    def test_gradient_shared_param_and_coeff_against_finite_difference(self):
        c = qcore.Circuit(2)
        c.ry(qcore.Param(0), 0)
        c.rz(qcore.Param(0, -0.5), 1)
        c.cx(0, 1)
        c.rx(qcore.Param(0, 0.75), 1)
        c.ry(qcore.Param(1), 0)
        terms = [("ZZ", 0.8), ("XI", -0.4), ("IY", 0.6)]
        values = [0.9, -0.35]

        value, grad = qcore.gradient(c, terms, values)
        self.assertAlmostEqual(value, qcore.expectation(c.bind(values), terms), delta=1e-12)

        step = 1e-6
        for i in range(len(values)):
            plus = list(values)
            minus = list(values)
            plus[i] += step
            minus[i] -= step
            fd = (
                qcore.expectation(c.bind(plus), terms) - qcore.expectation(c.bind(minus), terms)
            ) / (2 * step)
            self.assertAlmostEqual(grad[i], fd, delta=1e-7)

    def test_gradient_unused_param_is_zero(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        c.rz(qcore.Param(2), 0)
        _, grad = qcore.gradient(c, [("X", 1.0)], [0.4, 1.23, -0.5])
        self.assertEqual(len(grad), 3)
        self.assertEqual(grad[1], 0.0)

    def test_gradient_errors(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        with self.assertRaises(ValueError):
            qcore.gradient(c, [("Z", 1.0)], [])
        with self.assertRaises(ValueError):
            qcore.gradient(c, [("Z", 1.0)], [0.1, 0.2])

        measured = qcore.Circuit(1, 1)
        measured.ry(qcore.Param(0), 0)
        measured.measure(0, 0)
        with self.assertRaises(ValueError):
            qcore.gradient(measured, [("Z", 1.0)], [0.3])


class ParameterShiftTests(unittest.TestCase):
    def _entangled_circuit(self):
        c = qcore.Circuit(3)
        c.ry(qcore.Param(0), 0)
        c.ry(qcore.Param(1), 1)
        c.cx(0, 1)
        c.cx(1, 2)
        c.rz(qcore.Param(2, 0.5), 2)
        c.ry(qcore.Param(0, -0.5), 1)
        return c

    def test_parameter_shift_agrees_with_gradient(self):
        c = self._entangled_circuit()
        terms = [("ZZI", 1.0), ("IXI", 0.5), ("IIZ", -0.7)]
        values = [0.6, -0.4, 1.1]

        _, exact = qcore.gradient(c, terms, values)
        grad, errs = qcore.parameter_shift(c, terms, values, shots=20000, seed=42)
        self.assertEqual(len(grad), len(exact))
        self.assertEqual(len(errs), len(exact))
        for g, e, s in zip(grad, exact, errs):
            self.assertGreater(s, 0.0)
            self.assertLess(abs(g - e), 5 * s)

    def test_parameter_shift_seeded_repeatability(self):
        c = self._entangled_circuit()
        terms = [("ZZI", 1.0), ("IXI", 0.5)]
        values = [0.3, -0.7, 0.9]
        first = qcore.parameter_shift(c, terms, values, shots=500, seed=17)
        second = qcore.parameter_shift(c, terms, values, shots=500, seed=17)
        self.assertEqual(first, second)

    def test_parameter_shift_with_noise(self):
        c = self._entangled_circuit()
        terms = [("ZZI", 1.0), ("IXI", 0.5)]
        values = [0.3, -0.7, 0.9]
        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.01)
        grad, errs = qcore.parameter_shift(c, terms, values, shots=1000, seed=5, noise=noise)
        self.assertEqual(len(grad), 3)
        self.assertTrue(all(math.isfinite(x) for x in grad))
        self.assertTrue(all(math.isfinite(s) and s >= 0.0 for s in errs))

    def test_parameter_shift_bad_allocation_raises(self):
        c = qcore.Circuit(1)
        c.ry(qcore.Param(0), 0)
        with self.assertRaises(ValueError):
            qcore.parameter_shift(c, [("Z", 1.0)], [0.5], shots=100, allocation="bogus")


class TrotterTests(unittest.TestCase):
    def test_trotter_commuting_single_step_matches_exact_diagonal(self):
        terms = [("ZI", 0.4), ("IZ", -0.3), ("ZZ", 0.7)]
        t = 0.8
        evol = qcore.trotter(terms, 2, t, steps=1, order=1)

        # Prepare |++> via Session, then apply evolution.
        s = qcore.Session(2)
        prep = qcore.Circuit(2)
        prep.h(0)
        prep.h(1)
        s.apply(prep)
        s.apply(evol)
        got = s.statevector()

        # Diagonal eigenvalues of 0.4*Z_1 - 0.3*Z_0 + 0.7*Z_1 Z_0 on |q1 q0> (index = q0 + 2*q1).
        expected = np.empty(4, dtype=np.complex128)
        for idx in range(4):
            z0 = 1.0 if (idx & 1) == 0 else -1.0
            z1 = 1.0 if (idx & 2) == 0 else -1.0
            energy = 0.4 * z1 - 0.3 * z0 + 0.7 * z1 * z0
            expected[idx] = 0.5 * np.exp(-1j * energy * t)
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_trotter_param_time_matches_float_time(self):
        terms = [("XX", 0.5), ("ZI", 0.3), ("IY", -0.2)]
        t = 0.65
        fixed = qcore.trotter(terms, 2, t, steps=2, order=2)
        parametric = qcore.trotter(terms, 2, qcore.Param(0), steps=2, order=2)
        np.testing.assert_allclose(
            qcore.statevector(parametric.bind([t])),
            qcore.statevector(fixed),
            atol=1e-12,
        )

    def test_trotter_invalid_order_raises(self):
        with self.assertRaises(ValueError):
            qcore.trotter([("Z", 1.0)], 1, 0.5, steps=1, order=3)


class ControlledAndQpeTests(unittest.TestCase):
    def test_controlled_x_acts_as_cx(self):
        x_circ = qcore.Circuit(1)
        x_circ.x(0)
        cx_circ = qcore.controlled(x_circ)
        self.assertEqual(cx_circ.num_qubits, 2)

        for basis in range(4):
            s_ctrl = qcore.Session(2)
            s_ref = qcore.Session(2)
            prep = qcore.Circuit(2)
            if basis & 1:
                prep.x(0)
            if basis & 2:
                prep.x(1)
            ref = qcore.Circuit(2)
            ref.cx(0, 1)

            s_ctrl.apply(prep)
            s_ctrl.apply(cx_circ)
            s_ref.apply(prep)
            s_ref.apply(ref)
            np.testing.assert_allclose(s_ctrl.statevector(), s_ref.statevector(), atol=1e-12)

    def test_phase_estimation_exact_phase_and_powers(self):
        m = 3
        phi = 3 / 8
        u = qcore.Circuit(1)
        u.p(2 * math.pi * phi, 0)

        qpe = qcore.phase_estimation(m, u)
        probs = eval_probabilities(qpe, m)
        outcome = int(np.argmax(probs))
        self.assertAlmostEqual(probs[outcome], 1.0, delta=1e-12)
        self.assertAlmostEqual(qcore.phase_from_bits(outcome, m), 0.375, delta=1e-12)

        powers = []
        for j in range(m):
            p = qcore.Circuit(1)
            p.p((1 << j) * 2 * math.pi * phi, 0)
            powers.append(p)
        qpe_powers = qcore.phase_estimation_powers(m, powers)
        probs_powers = eval_probabilities(qpe_powers, m)
        np.testing.assert_allclose(probs_powers, probs, atol=1e-12)

    def test_phase_from_bits(self):
        self.assertEqual(qcore.phase_from_bits(int("110", 2), 3), 0.375)


if __name__ == "__main__":
    unittest.main()
