"""Tests for M27's shot-aware optimization in Python (docs/shot-aware-optimization.md D8)."""

import math
import unittest

import numpy as np
import qcore

GROUND = -math.sqrt(2.0)
TERMS = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
START = [0.5, -0.5, 0.5, -0.5]


def vqe_ansatz():
    c = qcore.Circuit(2)
    c.ry(qcore.Param(0), 0)
    c.ry(qcore.Param(1), 1)
    c.cx(0, 1)
    c.ry(qcore.Param(2), 0)
    c.ry(qcore.Param(3), 1)
    return c


def exact_energy(circuit, x):
    return qcore.expectation(circuit.bind(list(x)), TERMS)


class RequestAndEvaluationTests(unittest.TestCase):
    def test_request_fields(self):
        r = qcore.Request()
        self.assertEqual(
            (r.gradient, r.metric, r.hessian, r.value_shots, r.gradient_shots),
            (False, False, False, None, None),
        )
        r = qcore.Request(gradient=True, value_shots=10, gradient_shots=[1, 2])
        self.assertTrue(r.gradient)
        self.assertEqual((r.value_shots, r.gradient_shots), (10, [1, 2]))
        self.assertEqual(r, qcore.Request(gradient=True, value_shots=10, gradient_shots=[1, 2]))
        self.assertIn("gradient=True", repr(r))

    def test_evaluation_fields(self):
        e = qcore.Evaluation(1.5, gradient=[0.1, 0.2], metric=[[1, 0], [0, 2]], shots=40,
                             value_std_error=0.01, gradient_std_errors=[0.1, 0.1])
        self.assertEqual(e.value, 1.5)
        self.assertEqual(e.gradient, [0.1, 0.2])
        np.testing.assert_array_equal(e.metric, np.array([[1.0, 0.0], [0.0, 2.0]]))
        self.assertIsNone(e.hessian)
        self.assertEqual((e.shots, e.value_std_error, e.gradient_std_errors), (40, 0.01, [0.1, 0.1]))
        with self.assertRaises(ValueError):
            qcore.Evaluation(0.0, metric=[[1, 2, 3]])


class CostHelperTests(unittest.TestCase):
    def test_exact_cost_computes_only_what_is_requested(self):
        c = vqe_ansatz()
        cost = qcore.exact_cost(c, TERMS)
        e = cost(START, qcore.Request())
        self.assertEqual(e.value, exact_energy(c, START))
        self.assertIsNone(e.gradient)
        self.assertIsNone(e.metric)
        e = cost(START, qcore.Request(gradient=True, metric=True, hessian=True))
        value, grad = qcore.gradient(c, TERMS, START)
        self.assertEqual(e.gradient, grad)
        np.testing.assert_array_equal(e.metric, qcore.metric_tensor(c, START))
        self.assertEqual(e.hessian.shape, (4, 4))
        self.assertIsNone(e.shots)

    def test_shot_cost_reports_shots_and_errors(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100, seed=4)
        e = cost(START, qcore.Request(gradient=True, value_shots=300, gradient_shots=[10, 20, 30, 40]))
        # Two qubit-wise groups; two shifted estimates per parameter.
        self.assertEqual(e.shots, 2 * 300 + 2 * 2 * (10 + 20 + 30 + 40))
        self.assertEqual(len(e.gradient), 4)
        self.assertEqual(len(e.gradient_std_errors), 4)
        self.assertGreater(e.value_std_error, 0.0)
        # Same seed, same calls, same results.
        again = qcore.shot_cost(c, TERMS, 100, seed=4)
        self.assertEqual(
            again(START, qcore.Request(gradient=True, value_shots=300, gradient_shots=[10, 20, 30, 40])).value,
            e.value,
        )
        with self.assertRaises(ValueError):
            cost(START, qcore.Request(hessian=True))
        with self.assertRaises(ValueError):
            cost(START, qcore.Request(gradient=True, gradient_shots=[5]))
        with self.assertRaises(ValueError):
            qcore.shot_cost(c, TERMS, 100, allocation="nope")

    def test_sampled_allocation_is_unbiased(self):
        c = vqe_ansatz().bind(START)
        exact = qcore.expectation(c, TERMS)
        values = [qcore.estimate(c, TERMS, 400, seed=s, allocation="sampled")["value"] for s in range(100)]
        # Per-shot variance M² − ⟨O⟩² ≤ 4 with M = 2.
        sigma = math.sqrt(4.0 / (400 * 100))
        self.assertLess(abs(np.mean(values) - exact), 4 * sigma)

    def test_fidelity_exact_and_from_shots(self):
        c = qcore.Circuit(2)
        c.ry(qcore.Param(0), 0)
        c.ry(qcore.Param(1), 1)
        x, y = [0.4, -1.2], [1.1, 0.5]
        expected = math.cos((x[0] - y[0]) / 2) ** 2 * math.cos((x[1] - y[1]) / 2) ** 2
        self.assertAlmostEqual(qcore.fidelity(c, x, y), expected, delta=1e-12)
        shots = 4000
        estimate = qcore.fidelity(c, x, y, shots=shots, seed=9)
        sigma = math.sqrt(expected * (1 - expected) / shots)
        self.assertLess(abs(estimate - expected), 4 * sigma)
        self.assertEqual(estimate, qcore.fidelity(c, x, y, shots=shots, seed=9))
        measured = qcore.Circuit(1, 1)
        measured.h(0)
        measured.measure(0, 0)
        with self.assertRaises(ValueError):
            qcore.fidelity(measured, [], [])
        with self.assertRaises(ValueError):
            qcore.fidelity(c, x, y, shots=1)


class MinimizeRequestTests(unittest.TestCase):
    def test_pass_request_keeps_results_and_sends_requests(self):
        c = vqe_ansatz()
        plain = qcore.minimize(lambda x: qcore.gradient(c, TERMS, x), START, method="lbfgs")
        seen = []

        def fun(x, request):
            seen.append(request)
            return qcore.gradient(c, TERMS, x)

        with_request = qcore.minimize(fun, START, method="lbfgs", pass_request=True)
        np.testing.assert_array_equal(plain.x, with_request.x)
        self.assertEqual(plain.evaluations, with_request.evaluations)
        self.assertTrue(all(isinstance(r, qcore.Request) for r in seen))
        self.assertTrue(seen[0].gradient)
        self.assertIsNone(plain.shots)

    def test_newton_on_exact_cost_requests_hessians_only_at_iterates(self):
        c = vqe_ansatz()
        cost = qcore.exact_cost(c, TERMS)
        hessians = []

        def fun(x, request):
            hessians.append(request.hessian)
            return cost(x, request)

        aware = qcore.minimize(fun, START, method="newton", pass_request=True)
        full = qcore.minimize(lambda x: qcore.hessian(c, TERMS, x), START, method="newton")
        np.testing.assert_array_equal(aware.x, full.x)
        self.assertEqual(sum(hessians), len(full.history))

    def test_evaluation_shots_are_summed(self):
        def fun(x):
            return qcore.Evaluation(sum(v * v for v in x), gradient=[2 * v for v in x], shots=7)

        r = qcore.minimize(fun, [1.0, -1.0], method="gradient_descent", max_iterations=3)
        self.assertEqual(r.shots, 7 * r.evaluations)
        self.assertEqual(len(r.history_shots), len(r.history))
        self.assertEqual(r.history_shots[0], 7)


class IcansAndQnSpsaTests(unittest.TestCase):
    def test_icans_reaches_the_vqe_ground_energy(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100, seed=3)
        r = qcore.minimize(cost, START, method="icans", pass_request=True,
                           lipschitz=2.0, learning_rate=0.5, shot_budget=400_000, max_iterations=10_000)
        self.assertLess(exact_energy(c, r.x) - GROUND, 2e-2)
        self.assertEqual(r.reason, "shot_budget")
        self.assertGreater(r.shots, 0)

    def test_rosalin_reaches_the_vqe_ground_energy(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100, seed=3, allocation="sampled")
        r = qcore.minimize(cost, START, method="icans", pass_request=True,
                           lipschitz=2.0, learning_rate=0.5, shot_budget=400_000, max_iterations=10_000)
        self.assertLess(exact_energy(c, r.x) - GROUND, 2e-2)

    def test_icans_errors(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100)
        with self.assertRaisesRegex(ValueError, "pass_request=True"):
            qcore.minimize(cost, START, method="icans", lipschitz=2.0)
        with self.assertRaisesRegex(ValueError, "lipschitz"):
            qcore.minimize(cost, START, method="icans", pass_request=True)
        with self.assertRaisesRegex(ValueError, "2 / lipschitz"):
            qcore.minimize(cost, START, method="icans", pass_request=True, lipschitz=2.0, learning_rate=1.0)
        with self.assertRaisesRegex(ValueError, "standard errors"):
            qcore.minimize(lambda x, r: qcore.gradient(c, TERMS, x), START, method="icans",
                           pass_request=True, lipschitz=2.0)

    def test_qnspsa_with_exact_fidelity_finds_the_vqe_ground_energy(self):
        c = vqe_ansatz()
        r = qcore.minimize(lambda x: exact_energy(c, x), START, method="qnspsa",
                           fidelity=lambda x, y: qcore.fidelity(c, x, y),
                           a=0.5, max_iterations=300, seed=5)
        self.assertLess(exact_energy(c, r.x) - GROUND, 1e-3)
        self.assertEqual(r.reason, "max_iterations")
        with self.assertRaisesRegex(ValueError, "fidelity"):
            qcore.minimize(lambda x: exact_energy(c, x), START, method="qnspsa")
        with self.assertRaisesRegex(ValueError, "fidelity"):
            qcore.minimize(lambda x: exact_energy(c, x), START, method="qnspsa", fidelity=3)


if __name__ == "__main__":
    unittest.main()
