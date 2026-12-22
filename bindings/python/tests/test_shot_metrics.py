"""Tests for M28's shot-based and block-diagonal metrics in Python
(docs/shot-based-metrics.md D7)."""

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


class MetricTensorTests(unittest.TestCase):
    def test_exact_parts_are_entries_of_the_full_metric(self):
        c = vqe_ansatz()
        full = qcore.metric_tensor(c, START)
        np.testing.assert_array_equal(qcore.metric_tensor(c, START, approx="full"), full)
        block = qcore.metric_tensor(c, START, approx="block")
        diag = qcore.metric_tensor(c, START, approx="diag")
        # Layers: {0, 1}, then {2, 3}; no parameter is repeated, so entries agree.
        for a in range(4):
            for b in range(4):
                same_layer = (a // 2) == (b // 2)
                self.assertAlmostEqual(block[a, b], full[a, b] if same_layer else 0.0, places=12)
                self.assertAlmostEqual(diag[a, b], full[a, b] if a == b else 0.0, places=12)

    def test_shots_estimate_the_exact_matrix(self):
        c = vqe_ansatz()
        for approx in ("full", "block", "diag"):
            exact = qcore.metric_tensor(c, START, approx=approx)
            estimates = np.array(
                [
                    qcore.metric_tensor(c, START, approx=approx, shots=400, seed=s)
                    for s in range(60)
                ]
            )
            mean = estimates.mean(axis=0)
            sem = estimates.std(axis=0, ddof=1) / math.sqrt(len(estimates))
            self.assertTrue(np.all(np.abs(mean - exact) <= 4 * sem + 1e-12), approx)

    def test_the_same_seed_gives_the_same_matrix(self):
        c = vqe_ansatz()
        a = qcore.metric_tensor(c, START, approx="block", shots=100, seed=7)
        b = qcore.metric_tensor(c, START, approx="block", shots=100, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_errors(self):
        c = vqe_ansatz()
        with self.assertRaises(ValueError):
            qcore.metric_tensor(c, START, approx="banana")
        with self.assertRaises(ValueError):
            qcore.metric_tensor(c, START, shots=1)
        with self.assertRaises(ValueError):
            qcore.metric_tensor(c, START, approx="Full")


class RequestTests(unittest.TestCase):
    def test_metric_fields(self):
        r = qcore.Request()
        self.assertEqual((r.metric_approx, r.metric_shots), ("full", None))
        r = qcore.Request(metric=True, metric_approx="block", metric_shots=50)
        self.assertEqual((r.metric_approx, r.metric_shots), ("block", 50))
        self.assertEqual(r, qcore.Request(metric=True, metric_approx="block", metric_shots=50))
        self.assertNotEqual(r, qcore.Request(metric=True, metric_approx="diag", metric_shots=50))
        self.assertIn("metric_approx=\"block\"", repr(r))
        with self.assertRaises(ValueError):
            qcore.Request(metric_approx="banana")


class CostTests(unittest.TestCase):
    def test_exact_cost_returns_the_requested_part(self):
        c = vqe_ansatz()
        cost = qcore.exact_cost(c, TERMS)
        for approx in ("full", "block", "diag"):
            e = cost(START, qcore.Request(metric=True, metric_approx=approx))
            np.testing.assert_array_equal(e.metric, qcore.metric_tensor(c, START, approx=approx))

    def test_shot_cost_answers_a_metric_request(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100, seed=3)
        request = qcore.Request(
            metric=True, metric_approx="block", metric_shots=250, value_shots=40
        )
        e = cost(START, request)
        self.assertEqual(e.metric.shape, (4, 4))
        np.testing.assert_allclose(e.metric, e.metric.T)
        # Two qubit-wise groups for the value, two layers of 250 shots for the metric.
        self.assertEqual(e.shots, 2 * 40 + 2 * 250)
        with self.assertRaises(ValueError):
            cost(START, qcore.Request(hessian=True))

    def test_metric_requests_leave_value_draws_alone(self):
        c = vqe_ansatz()
        plain = qcore.shot_cost(c, TERMS, 200, seed=8)
        asking = qcore.shot_cost(c, TERMS, 200, seed=8)
        for call in range(3):
            a = plain(START, qcore.Request(gradient=True))
            b = asking(START, qcore.Request(gradient=True, metric=call != 1))
            self.assertEqual(a.value, b.value)
            self.assertEqual(a.gradient, b.gradient)
            self.assertEqual(b.metric is None, call == 1)


class QngTests(unittest.TestCase):
    def test_options_reach_the_request(self):
        c = vqe_ansatz()
        inner = qcore.exact_cost(c, TERMS)
        seen = []

        def fun(x, request):
            seen.append(request)
            return inner(x, request)

        qcore.minimize(
            fun,
            START,
            method="qng",
            pass_request=True,
            metric="block",
            value_shots=11,
            gradient_shots=22,
            metric_shots=33,
            max_iterations=3,
        )
        iterates = [r for r in seen if r.metric]
        self.assertTrue(iterates)
        for r in iterates:
            self.assertEqual(
                (r.metric_approx, r.value_shots, r.gradient_shots, r.metric_shots),
                ("block", 11, [22] * 4, 33),
            )

    def test_shot_options_need_pass_request(self):
        c = vqe_ansatz()
        fun = lambda x: qcore.metric_evaluation(c, TERMS, x)
        for option in (
            {"metric": "block"},
            {"value_shots": 10},
            {"gradient_shots": 10},
            {"metric_shots": 10},
            {"shot_budget": 1000},
        ):
            with self.subTest(option=option):
                with self.assertRaises(ValueError):
                    qcore.minimize(fun, START, method="qng", **option)
        # `absolute_metric` needs no request.
        r = qcore.minimize(fun, START, method="qng", absolute_metric=True, max_iterations=2)
        self.assertEqual(r.iterations, 2)

    def test_option_errors(self):
        c = vqe_ansatz()
        fun = lambda x, request: qcore.exact_cost(c, TERMS)(x, request)
        with self.assertRaises(ValueError):
            qcore.minimize(fun, START, method="qng", pass_request=True, metric="banana")
        with self.assertRaises(ValueError):
            qcore.minimize(fun, START, method="qng", pass_request=True, value_shots=-1)
        with self.assertRaises(ValueError):
            qcore.minimize(fun, START, method="qng", pass_request=True, absolute_metric=1.5)

    def test_shot_budget_stops_the_run(self):
        c = vqe_ansatz()
        cost = qcore.shot_cost(c, TERMS, 100, seed=1)
        r = qcore.minimize(
            cost,
            START,
            method="qng",
            pass_request=True,
            absolute_metric=True,
            regularization=1e-2,
            shot_budget=20_000,
            max_iterations=1000,
            gradient_tolerance=0.0,
        )
        self.assertEqual(r.reason, "shot_budget")
        self.assertLessEqual(r.shots, 20_000 + r.history_shots[0])

    def test_a_budget_on_a_cost_without_shots_is_a_value_error(self):
        c = vqe_ansatz()
        cost = qcore.exact_cost(c, TERMS)
        with self.assertRaises(ValueError):
            qcore.minimize(
                cost, START, method="qng", pass_request=True, shot_budget=1000, max_iterations=2
            )

    def test_qng_from_shots_reaches_the_ground_energy(self):
        c = vqe_ansatz()
        for approx in ("full", "block"):
            gaps = []
            for seed in range(5):
                cost = qcore.shot_cost(c, TERMS, 1000, seed=seed)
                r = qcore.minimize(
                    cost,
                    START,
                    method="qng",
                    pass_request=True,
                    metric=approx,
                    absolute_metric=True,
                    regularization=1e-2,
                    learning_rate=0.1,
                    max_iterations=60,
                    gradient_tolerance=0.0,
                )
                gaps.append(abs(exact_energy(c, r.x) - GROUND))
            self.assertLess(sorted(gaps)[len(gaps) // 2], 1e-2, approx)


if __name__ == "__main__":
    unittest.main()
