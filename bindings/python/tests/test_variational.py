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
        for order in (0, 3, 5, 14):
            with self.assertRaises(ValueError):
                qcore.trotter([("Z", 1.0)], 1, 0.5, steps=1, order=order)

    def test_suzuki_orders_converge_to_exact_evolution(self):
        terms = [("XX", 0.5), ("ZI", 0.3), ("IY", -0.2)]
        t = 0.9
        h = np.zeros((4, 4), dtype=complex)
        pauli = {
            "I": np.eye(2),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.diag([1, -1]),
        }
        for label, c in terms:
            # Labels put qubit 0 last (Qiskit order), as does np.kron(left, right).
            h += c * np.kron(pauli[label[0]], pauli[label[1]])
        w, v = np.linalg.eigh(h)
        exact = v @ np.diag(np.exp(-1j * w * t)) @ v.conj().T[:, 0]
        errors = [
            np.linalg.norm(qcore.statevector(qcore.trotter(terms, 2, t, steps=1, order=k)) - exact)
            for k in (2, 4, 6)
        ]
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[2], errors[1])
        fixed = qcore.trotter(terms, 2, t, steps=2, order=4)
        parametric = qcore.trotter(terms, 2, qcore.Param(0), steps=2, order=4)
        np.testing.assert_allclose(
            qcore.statevector(parametric.bind([t])), qcore.statevector(fixed), atol=1e-12
        )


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

    def test_iterative_phase_estimation_matches_qpe_keys(self):
        m = 3
        phi = 3 / 8
        powers = []
        for j in range(m):
            p = qcore.Circuit(1)
            p.p((1 << j) * 2 * math.pi * phi, 0)
            powers.append(p)
        # U = P(2*pi*phi) has phase 0 on |0> (the default target) and phi on |1>.
        ipe = qcore.iterative_phase_estimation(m, powers)
        self.assertEqual(ipe.num_qubits, 2)
        self.assertEqual(qcore.run(ipe, 32, seed=3), {"000": 32})
        prep = qcore.Circuit(1)
        prep.x(0)
        ipe = qcore.iterative_phase_estimation_from(m, prep, powers)
        counts = qcore.run(ipe, 64, seed=7)
        self.assertEqual(counts, {"110": 64})
        self.assertAlmostEqual(qcore.phase_from_bits(int("110", 2), m), phi, delta=1e-12)
        # The QPE circuit from the same state gives the same key.
        qpe = qcore.phase_estimation_powers(m, powers)
        probs = eval_probabilities(qpe, m)
        self.assertAlmostEqual(probs[int("110", 2)], 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            qcore.iterative_phase_estimation_from(m, qcore.Circuit(2), powers)

    def test_phase_from_bits(self):
        self.assertEqual(qcore.phase_from_bits(int("110", 2), 3), 0.375)


def quadratic(c):
    """f(x) = 1/2 sum c_i x_i^2 with its gradient."""
    return lambda x: (0.5 * sum(ci * v * v for ci, v in zip(c, x)), [ci * v for ci, v in zip(c, x)])


def rosenbrock(x):
    a, b = x
    return (
        (1 - a) ** 2 + 100 * (b - a * a) ** 2,
        [-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)],
    )


def vqe_problem():
    ansatz = qcore.Circuit(2)
    ansatz.ry(qcore.Param(0), 0)
    ansatz.ry(qcore.Param(1), 1)
    ansatz.cx(0, 1)
    ansatz.ry(qcore.Param(2), 0)
    ansatz.ry(qcore.Param(3), 1)
    return ansatz, [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]


class MinimizeTests(unittest.TestCase):
    """`qcore.minimize` mirrors the Rust tests of `qcore_rt::optimize`."""

    def test_gradient_descent_two_steps_by_hand(self):
        r = qcore.minimize(quadratic([1.0, 4.0]), [1.0, 2.0], method="gradient_descent",
                           learning_rate=0.1, max_iterations=2, gradient_tolerance=0.0)
        np.testing.assert_allclose(r.x, [0.81, 0.72], atol=1e-15)
        self.assertEqual((r.iterations, r.evaluations), (2, 3))
        self.assertEqual(r.reason, "max_iterations")
        self.assertFalse(r.converged)
        self.assertEqual(len(r.history), 3)
        self.assertEqual(r.history[0][:2], (0, 0.5 * (1.0 + 16.0)))

    def test_momentum_three_steps_by_hand(self):
        r = qcore.minimize(quadratic([1.0, 4.0]), [1.0, 2.0], method="gradient_descent",
                           learning_rate=0.1, momentum=0.5, max_iterations=3,
                           gradient_tolerance=0.0)
        np.testing.assert_allclose(r.x, [0.614, -0.248], atol=1e-15)

    def test_every_gradient_method_reaches_a_quadratic_minimum(self):
        c = [1.0, 2.0, 3.0]
        for method, options in [
            ("gradient_descent", {"learning_rate": 0.2, "max_iterations": 2000}),
            ("adam", {"learning_rate": 0.05, "max_iterations": 20000, "gradient_tolerance": 1e-9}),
            ("lbfgs", {}),
        ]:
            with self.subTest(method=method):
                r = qcore.minimize(quadratic(c), [1.0, 1.0, 1.0], method=method, **options)
                np.testing.assert_allclose(r.x, [0.0] * 3, atol=1e-6)

    def test_lbfgs_solves_rosenbrock(self):
        r = qcore.minimize(rosenbrock, [-1.2, 1.0], method="lbfgs")
        self.assertTrue(r.converged)
        self.assertEqual(r.reason, "gradient_tolerance")
        np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)

    def test_result_types(self):
        r = qcore.minimize(quadratic([1.0]), [1.0])
        self.assertIsInstance(r.x, np.ndarray)
        self.assertEqual(r.x.dtype, np.float64)
        self.assertEqual(r.history[0][0], 0)
        self.assertIsNotNone(r.history[0][2])
        self.assertIn("OptimizeResult(", repr(r))
        with self.assertRaises(AttributeError):
            r.value = 0.0

    def test_spsa_is_seeded_and_needs_no_gradient(self):
        def noisy(rng):
            return lambda x: sum(v * v for v in x) + 0.01 * (rng.random() - 0.5)

        runs = []
        for seed in (3, 3, 4):
            rng = np.random.default_rng(7)
            runs.append(qcore.minimize(noisy(rng), [1.0, -1.0, 1.0], method="spsa",
                                       a=0.5, max_iterations=500, seed=seed))
        self.assertEqual(list(runs[0].x), list(runs[1].x))
        self.assertNotEqual(list(runs[0].x), list(runs[2].x))
        self.assertLess(runs[0].value, 0.05)
        self.assertEqual(runs[0].evaluations, 2 * 500 + 1)
        self.assertFalse(runs[0].converged)
        self.assertTrue(all(h[2] is None for h in runs[0].history))

    def test_jac_defaults(self):
        # A value-only function works with SPSA without `jac`, and needs jac=False elsewhere.
        r = qcore.minimize(lambda x: x[0] ** 2, [1.0], method="spsa", max_iterations=5)
        self.assertEqual(r.iterations, 5)
        with self.assertRaises(ValueError):
            qcore.minimize(lambda x: x[0] ** 2, [1.0], method="adam")
        with self.assertRaises(ValueError):
            qcore.minimize(quadratic([1.0]), [1.0], method="spsa", max_iterations=2)

    def test_vqe_with_lbfgs_on_exact_gradients(self):
        ansatz, hamiltonian = vqe_problem()
        r = qcore.minimize(lambda x: qcore.gradient(ansatz, hamiltonian, x),
                           [0.5, -0.5, 0.5, -0.5], method="lbfgs")
        self.assertAlmostEqual(r.value, -math.sqrt(2), delta=1e-6)

    def test_vqe_with_spsa_on_shots(self):
        ansatz, hamiltonian = vqe_problem()
        calls = [0]
        last = {}

        def energy(x):
            calls[0] += 1
            e = qcore.estimate(ansatz.bind(x), hamiltonian, shots=4000, seed=1000 + calls[0])
            last["std_error"] = e["std_error"]
            return e["value"]

        r = qcore.minimize(energy, [0.5, -0.5, 0.5, -0.5], method="spsa", a=0.6,
                           max_iterations=300, seed=5)
        exact, _ = qcore.gradient(ansatz, hamiltonian, list(r.x))
        self.assertLessEqual(abs(r.value - exact), 5 * last["std_error"])
        self.assertLess(exact, -1.3)

    def test_vqe_with_calibrated_resampled_spsa(self):
        ansatz, hamiltonian = vqe_problem()
        calls = [0]
        last = {}

        def energy(x):
            calls[0] += 1
            e = qcore.estimate(ansatz.bind(x), hamiltonian, shots=4000, seed=1000 + calls[0])
            last["std_error"] = e["std_error"]
            return e["value"]

        r = qcore.minimize(energy, [0.5, -0.5, 0.5, -0.5], method="spsa",
                           max_iterations=150, seed=5, resamplings=2, calibration_steps=10,
                           target_magnitude=0.3, calibration_seed=3)
        self.assertEqual(r.evaluations, 2 * 10 + 2 * 2 * 150 + 1)
        exact, _ = qcore.gradient(ansatz, hamiltonian, list(r.x))
        self.assertLessEqual(abs(r.value - exact), 5 * last["std_error"])
        self.assertLess(exact, -1.3)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown method"):
            qcore.minimize(quadratic([1.0]), [1.0], method="bfgs")
        with self.assertRaisesRegex(ValueError, "unknown option `lr`"):
            qcore.minimize(quadratic([1.0]), [1.0], method="adam", lr=0.1)
        with self.assertRaisesRegex(ValueError, "must be a number"):
            qcore.minimize(quadratic([1.0]), [1.0], method="adam", learning_rate="fast")
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            qcore.minimize(quadratic([1.0]), [1.0], method="adam", learning_rate=0.0)
        with self.assertRaisesRegex(ValueError, "empty"):
            qcore.minimize(quadratic([1.0]), [])
        with self.assertRaisesRegex(ValueError, "gradient, metric, Hessian or constraint has 1 entries, expected 2"):
            qcore.minimize(lambda x: (0.0, [0.0]), [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "not finite"):
            qcore.minimize(lambda x: (float("nan"), [0.0]), [1.0])

    def test_exceptions_in_fun_propagate_unchanged(self):
        class Boom(Exception):
            pass

        def fun(x):
            raise Boom("from fun")

        with self.assertRaises(Boom):
            qcore.minimize(fun, [1.0])


if __name__ == "__main__":
    unittest.main()
