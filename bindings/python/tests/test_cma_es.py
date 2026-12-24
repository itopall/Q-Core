"""CMA-ES through `qcore.minimize(..., method="cma_es")` (M30).

Mirrors `crates/qcore-rt/tests/optimize_cma_es.rs` (`docs/cma-es.md`, D1-D8); the
reference runs are in `fixtures/scipy/cma_es.json`.
"""

import json
import math
import random
import unittest
from pathlib import Path

import numpy as np
import qcore

ROOT = Path(__file__).resolve().parents[3]
TOLERANCE = 1e-10

REASONS = {
    "ValueTolerance": ("value_tolerance", True),
    "StepTolerance": ("step_tolerance", True),
    "MaxEvaluations": ("max_evaluations", False),
    "RoundingErrors": ("rounding_errors", False),
    "Diverged": ("diverged", False),
}


# --- the fixture's costs, in the generator's arithmetic order -----------------------


def sphere(x):
    total = 0.0
    for v in x:
        total += v * v
    return total


def ellipsoid2(x):
    return x[0] * x[0] + 1e4 * (x[1] * x[1])


def ellipsoid5(x):
    total = 0.0
    for weight, v in zip((1.0, 10.0, 1e2, 1e3, 1e4), x):
        total += weight * (v * v)
    return total


def rosenbrock(x):
    total = 0.0
    for i in range(len(x) - 1):
        a = x[i + 1] - x[i] * x[i]
        b = 1.0 - x[i]
        total += 100.0 * (a * a) + b * b
    return total


def corner(x):
    total = 0.0
    for v in x:
        total += (1.0 - v) * (3.0 - v)
    return total


FUNCTIONS = {
    "sphere": sphere,
    "ellipsoid2": ellipsoid2,
    "ellipsoid5": ellipsoid5,
    "rosenbrock2": rosenbrock,
    "rosenbrock5": rosenbrock,
    "corner": corner,
}


def run(fun, x0, **options):
    """The result and every `(point, value)` evaluated in call order."""
    calls = []

    def recorded(x):
        value = fun(x)
        calls.append((list(x), value))
        return value

    return qcore.minimize(recorded, x0, method="cma_es", **options), calls


def best(calls):
    """The first call with the lowest value."""
    winner = calls[0]
    for call in calls[1:]:
        if call[1] < winner[1]:
            winner = call
    return winner


def clip(point, bounds):
    out = []
    for v, (lo, hi) in zip(point, bounds):
        if lo is not None and v < lo:
            v = lo
        if hi is not None and v > hi:
            v = hi
        out.append(v)
    return out


class CmaEsFixtureTests(unittest.TestCase):
    def test_runs_follow_the_reference(self):
        with open(ROOT / "fixtures" / "scipy" / "cma_es.json") as f:
            cases = json.load(f)["cases"]
        self.assertEqual(len(cases), 9)
        for case in cases:
            with self.subTest(case=case["name"]):
                o = case["options"]
                bounds = [tuple(p) for p in o["bounds"]] if o["bounds"] is not None else None
                options = {
                    "initial_step": o["initial_step"],
                    "population": o["population"],
                    "max_evaluations": o["max_evaluations"],
                    "value_tolerance": o["value_tolerance"],
                    "step_tolerance": o["step_tolerance"],
                    "seed": o["seed"],
                    "return_mean": False,
                }
                if bounds is not None:
                    options["bounds"] = bounds
                r, calls = run(FUNCTIONS[case["function"]], case["start"], **options)

                reason, converged = REASONS[case["reason"]]
                self.assertEqual(r.evaluations, case["evaluations"])
                self.assertEqual(r.iterations, case["iterations"])
                self.assertEqual(len(calls), r.evaluations)
                self.assertEqual(r.reason, reason)
                self.assertEqual(r.converged, converged)
                np.testing.assert_allclose(r.x, case["x"], rtol=0, atol=TOLERANCE)
                self.assertAlmostEqual(r.value, case["fun"], delta=TOLERANCE)

                self.assertEqual(calls[0][0], case["start"])
                self.assertAlmostEqual(calls[0][1], case["start_value"], delta=TOLERANCE)
                generations = case["generations"]
                self.assertEqual(len(generations), r.iterations)
                pop = o["population"]
                for k, g in enumerate(generations):
                    chunk = calls[1 + k * pop : 1 + (k + 1) * pop]
                    for raw, (x, _) in zip(g["points"], chunk):
                        expected = clip(raw, bounds) if bounds is not None else raw
                        np.testing.assert_allclose(x, expected, rtol=0, atol=TOLERANCE)


class CmaEsMinimaTests(unittest.TestCase):
    def test_analytic_minima(self):
        def quadratic(x):
            a, b = x[0] - 1.0, x[1] + 2.0
            return a * a + 4.0 * (b * b) + a * b - 3.0

        def face(x):
            a, b, c = x[0] - 2.0, x[1] - 0.3, x[2] + 0.4
            return a * a + b * b + c * c

        box = [(-1.0, 1.0)] * 3
        problems = [
            ("quadratic", {}, quadratic, [0.3, 0.4], [1.0, -2.0]),
            ("rosenbrock", {}, rosenbrock, [-1.2, 1.0], [1.0, 1.0]),
            ("face", {"bounds": box}, face, [0.0, 0.0, 0.0], [1.0, 0.3, -0.4]),
            ("corner", {"bounds": box}, corner, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ("rosenbrock, corner", {"bounds": box}, rosenbrock, [-0.5, 0.5, 0.0], [1.0, 1.0, 1.0]),
        ]
        for seed in range(5):
            for name, opts, f, start, minimum in problems:
                with self.subTest(problem=name, seed=seed):
                    r, _ = run(f, start, seed=seed, **opts)
                    np.testing.assert_allclose(r.x, minimum, rtol=0, atol=1e-6)
                    self.assertTrue(r.converged, r.reason)

    def test_vqe_reaches_the_ground_energy(self):
        hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
        ansatz = qcore.Circuit(2)
        ansatz.ry(qcore.Param(0), 0)
        ansatz.ry(qcore.Param(1), 1)
        ansatz.cx(0, 1)
        ansatz.ry(qcore.Param(2), 0)
        ansatz.ry(qcore.Param(3), 1)

        def energy(x):
            return qcore.expectation(ansatz.bind(x), hamiltonian)

        bounds = [(-math.pi, math.pi)] * 4
        for seed in range(8):
            with self.subTest(seed=seed):
                r, calls = run(energy, [0.5, -0.5, 0.5, -0.5], seed=seed, bounds=bounds)
                self.assertLessEqual(abs(r.value + math.sqrt(2.0)), 1e-6)
                self.assertTrue(r.converged, r.reason)
                self.assertTrue(all(abs(v) <= math.pi for x, _ in calls for v in x))


class CmaEsBoundsTests(unittest.TestCase):
    def test_no_evaluation_leaves_the_box(self):
        bounds = [(-0.25, 0.5), (None, 0.75), (0.1, 0.1)]

        def shifted(x):
            return sphere([x[0] - 3.0, x[1] - 3.0, x[2] - 3.0])

        for return_mean in (False, True):
            with self.subTest(return_mean=return_mean):
                r, calls = run(shifted, [0.0, 0.0, 0.1], bounds=bounds, return_mean=return_mean)
                clipped = 0
                for x, _ in calls:
                    for v, (lo, hi) in zip(x, bounds):
                        if lo is not None:
                            self.assertGreaterEqual(v, lo)
                        if hi is not None:
                            self.assertLessEqual(v, hi)
                    if x[0] == 0.5 and x[1] == 0.75:
                        clipped += 1
                self.assertGreater(clipped, 0)
                np.testing.assert_allclose(r.x, [0.5, 0.75, 0.1], rtol=0, atol=1e-6)
                self.assertTrue(r.converged, r.reason)

    def test_bounds_that_are_never_reached_change_nothing(self):
        r_free, c_free = run(rosenbrock, [-1.2, 1.0])
        r_box, c_box = run(rosenbrock, [-1.2, 1.0], bounds=[(-1e3, 1e3)] * 2)
        self.assertEqual(c_box, c_free)
        self.assertEqual((list(r_box.x), r_box.value), (list(r_free.x), r_free.value))


class CmaEsTerminationTests(unittest.TestCase):
    def test_a_flat_cost_ends_after_a_full_window(self):
        for n, window in ((1, 18), (2, 20), (4, 25)):
            with self.subTest(n=n):
                r, _ = run(lambda _x: 2.5, [0.0] * n)
                self.assertEqual((r.reason, r.converged), ("value_tolerance", True))
                self.assertEqual(r.iterations, window)
                self.assertEqual((list(r.x), r.value), ([0.0] * n, 2.5))

    def test_value_tolerance_bounds_the_recent_costs(self):
        tol = 1e-3
        r, calls = run(sphere, [1.5, -0.8], value_tolerance=tol)
        self.assertEqual((r.reason, r.converged), ("value_tolerance", True))
        pop, window = 6, 20

        def spread(g):
            gen_costs = [v for _, v in calls[1 + (g - 1) * pop : 1 + g * pop]]
            recent = [r.history[i][1] for i in range(g + 1 - window, g + 1)]
            combined = gen_costs + recent
            return max(combined) - min(combined)

        last = r.iterations
        self.assertLessEqual(spread(last), tol)
        for g in range(window, last):
            self.assertGreater(spread(g), tol, f"generation {g} should have ended it")

        r_tight, _ = run(sphere, [1.5, -0.8], value_tolerance=1e-9)
        self.assertEqual(r_tight.reason, "value_tolerance")
        self.assertLess(r.iterations, r_tight.iterations)

    def test_step_tolerance_ends_a_run(self):
        coarse, _ = run(sphere, [1.5, -0.8], value_tolerance=0.0, step_tolerance=1e-2)
        fine, _ = run(sphere, [1.5, -0.8], value_tolerance=0.0, step_tolerance=1e-6)
        for r, tol in ((coarse, 1e-2), (fine, 1e-6)):
            self.assertEqual((r.reason, r.converged), ("step_tolerance", True))
            np.testing.assert_allclose(r.x, [0.0, 0.0], rtol=0, atol=10.0 * tol)
        self.assertLess(coarse.iterations, fine.iterations)

    def test_an_ill_conditioned_covariance_ends_a_run(self):
        r, _ = run(
            lambda x: x[0] * x[0] + 1e18 * (x[1] * x[1]),
            [1.0, 1.0],
            value_tolerance=0.0,
            step_tolerance=0.0,
        )
        self.assertEqual((r.reason, r.converged), ("rounding_errors", False))

    def test_a_cost_without_a_minimum_diverges(self):
        r, calls = run(lambda x: x[0], [0.0, 0.0])
        self.assertEqual((r.reason, r.converged), ("diverged", False))
        self.assertLess(r.iterations, 200)
        self.assertEqual(r.value, best(calls)[1])
        self.assertLess(r.value, -1e3)
        self.assertGreater(r.value, -1e6)

    def test_max_evaluations_is_never_passed(self):
        pop = 6
        for return_mean in (False, True):
            extra = int(return_mean)
            for limit in range(pop + 1 + extra, 40):
                with self.subTest(return_mean=return_mean, limit=limit):
                    r, calls = run(
                        rosenbrock,
                        [-1.2, 1.0],
                        max_evaluations=limit,
                        return_mean=return_mean,
                    )
                    self.assertEqual((r.reason, r.converged), ("max_evaluations", False))
                    self.assertEqual(r.evaluations, len(calls))
                    self.assertLessEqual(r.evaluations, limit)
                    self.assertEqual(r.iterations, (limit - 1 - extra) // pop)
                    self.assertEqual(r.evaluations, 1 + pop * r.iterations + extra)


class CmaEsResultTests(unittest.TestCase):
    def test_the_best_evaluated_point_is_returned(self):
        for seed in range(5):
            for start in ([-1.2, 1.0], [1.0, 1.0]):
                with self.subTest(seed=seed, start=start):
                    r, calls = run(rosenbrock, start, max_evaluations=100, seed=seed)
                    win_x, win_v = best(calls)
                    self.assertEqual((list(r.x), r.value), (win_x, win_v))
                    self.assertLessEqual(r.value, rosenbrock(start))
            r_opt, _ = run(rosenbrock, [1.0, 1.0], max_evaluations=100, seed=seed)
            self.assertEqual(list(r_opt.x), [1.0, 1.0])

    def test_return_mean_adds_one_evaluation_at_the_mean(self):
        box = [(-1.0, 1.0)] * 3
        start = [0.2, -0.3, 0.1]
        a, a_calls = run(corner, start, bounds=box)
        b, b_calls = run(corner, start, bounds=box, return_mean=True)
        self.assertEqual(b.evaluations, a.evaluations + 1)
        self.assertEqual(b_calls[: len(a_calls)], a_calls)
        self.assertEqual((list(b.x), b.value), b_calls[-1])
        self.assertEqual((b.iterations, b.reason, b.history), (a.iterations, a.reason, a.history))

        r, calls = run(rosenbrock, [-1.2, 1.0], max_evaluations=60, return_mean=True)
        self.assertEqual((list(r.x), r.value), calls[-1])
        self.assertTrue(all(x != list(r.x) for x, _ in calls[:-1]))


class CmaEsAccountingTests(unittest.TestCase):
    def test_accounting_and_requests(self):
        values = []

        def fun(x, request):
            self.assertEqual(request, qcore.Request())
            v = rosenbrock(x)
            values.append(v)
            return qcore.Evaluation(v, gradient=[math.nan], shots=len(values))

        r = qcore.minimize(
            fun,
            [-1.2, 1.0],
            method="cma_es",
            pass_request=True,
            max_evaluations=100,
            return_mean=True,
        )
        n = len(values)
        self.assertEqual(r.evaluations, n)
        self.assertEqual(r.iterations, 16)
        self.assertEqual(n, 1 + 6 * 16 + 1)
        self.assertEqual(r.shots, n * (n + 1) // 2)
        self.assertIsNone(r.max_violation)

        self.assertEqual(len(r.history), r.iterations + 1)
        self.assertEqual(len(r.history_shots), r.iterations + 1)
        self.assertEqual(r.history[0][1], values[0])
        for k, (step, shots) in enumerate(zip(r.history, r.history_shots)):
            self.assertEqual(step[0], k)
            self.assertIsNone(step[2])
            count = 1 + 6 * k
            self.assertEqual(shots, count * (count + 1) // 2)
            if k > 0:
                self.assertEqual(step[1], min(values[count - 6 : count]))

    def test_defaults_are_the_documented_ones(self):
        default_max = math.floor(100 * 6 + 150 * (5**2) * math.sqrt(6))
        spelled = {
            "initial_step": 0.5,
            "population": 6,
            "max_evaluations": default_max,
            "value_tolerance": 1e-12,
            "step_tolerance": 1e-11,
            "seed": 0,
            "return_mean": False,
        }
        _, pts_default = run(rosenbrock, [-1.2, 1.0])
        _, pts_spelled = run(rosenbrock, [-1.2, 1.0], **spelled)
        _, pts_none = run(rosenbrock, [-1.2, 1.0], population=None, max_evaluations=None)
        self.assertEqual(pts_default, pts_spelled)
        self.assertEqual(pts_default, pts_none)

        # A noisy run whose tests of D4 stay unmet up to the limit; most seeds end earlier.
        def noisy_cost():
            rng = random.Random(1)
            return lambda x: sphere(x) + 0.5 * rng.random()

        r_unset = qcore.minimize(
            noisy_cost(),
            [1.0, 1.0],
            method="cma_es",
            value_tolerance=0.0,
            step_tolerance=0.0,
        )
        r_set = qcore.minimize(
            noisy_cost(),
            [1.0, 1.0],
            method="cma_es",
            max_evaluations=default_max,
            value_tolerance=0.0,
            step_tolerance=0.0,
        )
        self.assertEqual(r_unset.reason, "max_evaluations")
        self.assertEqual(r_set.reason, "max_evaluations")
        self.assertEqual(r_unset.evaluations, r_set.evaluations)
        self.assertEqual(r_unset.evaluations, 1 + 6 * ((default_max - 1) // 6))

    def test_every_option_changes_the_run(self):
        base_r, base_c = run(rosenbrock, [-1.2, 1.0])

        _, c_step = run(rosenbrock, [-1.2, 1.0], initial_step=1.0)
        self.assertNotEqual(c_step[1], base_c[1])

        _, c_pop = run(rosenbrock, [-1.2, 1.0], population=8)
        self.assertNotEqual(c_pop[7], base_c[7])

        r_max, _ = run(rosenbrock, [-1.2, 1.0], max_evaluations=20)
        self.assertEqual((r_max.reason, r_max.evaluations), ("max_evaluations", 19))

        r_vt, _ = run(sphere, [1.5, -0.8], value_tolerance=1e-2, step_tolerance=0.0)
        self.assertEqual(r_vt.reason, "value_tolerance")

        r_st, _ = run(sphere, [1.5, -0.8], value_tolerance=0.0, step_tolerance=1e-2)
        self.assertEqual(r_st.reason, "step_tolerance")

        _, c_seed = run(rosenbrock, [-1.2, 1.0], seed=1)
        self.assertNotEqual(c_seed[1], base_c[1])

        r_mean, _ = run(rosenbrock, [-1.2, 1.0], return_mean=True)
        self.assertEqual(r_mean.evaluations, base_r.evaluations + 1)

        r_box, _ = run(rosenbrock, [0.0, 0.0], bounds=[(-0.1, 0.1), (-0.1, 0.1)])
        self.assertTrue(all(abs(v) <= 0.1 for v in r_box.x))

    def test_jac_defaults_to_false(self):
        r, calls = run(sphere, [1.5, -0.8])
        self.assertTrue(r.converged)
        with self.assertRaisesRegex(ValueError, "with jac=False, fun must return a float"):
            run(lambda x: (sphere(x), [0.0, 0.0]), [1.5, -0.8])
        # A gradient nobody asked for is ignored, even a NaN one.
        _, jac_calls = run(lambda x: (sphere(x), [math.nan, math.nan]), [1.5, -0.8], jac=True)
        self.assertEqual([x for x, _ in jac_calls], [x for x, _ in calls])

    def test_seed_decides_the_run(self):
        r1, c1 = run(rosenbrock, [-1.2, 1.0], seed=3)
        r2, c2 = run(rosenbrock, [-1.2, 1.0], seed=3)
        self.assertEqual(c1, c2)
        self.assertEqual(
            (list(r1.x), r1.value, r1.evaluations, r1.iterations, r1.reason, r1.converged),
            (list(r2.x), r2.value, r2.evaluations, r2.iterations, r2.reason, r2.converged),
        )
        _, c3 = run(rosenbrock, [-1.2, 1.0], seed=4)
        self.assertNotEqual(c1[1], c3[1])


class CmaEsErrorTests(unittest.TestCase):
    def test_options_out_of_range_and_wrong_types(self):
        expected_names = (
            "initial_step, population, max_evaluations, value_tolerance, "
            "step_tolerance, seed, return_mean, bounds"
        )
        cases = [
            ({"initial_step": 0.0}, "initial_step must be positive and finite"),
            ({"initial_step": -1.0}, "initial_step must be positive and finite"),
            ({"initial_step": math.nan}, "initial_step must be positive and finite"),
            ({"initial_step": math.inf}, "initial_step must be positive and finite"),
            ({"value_tolerance": -1e-9}, "value_tolerance must be non-negative and finite"),
            ({"value_tolerance": math.nan}, "value_tolerance must be non-negative and finite"),
            ({"value_tolerance": math.inf}, "value_tolerance must be non-negative and finite"),
            ({"step_tolerance": -1e-9}, "step_tolerance must be non-negative and finite"),
            ({"step_tolerance": math.nan}, "step_tolerance must be non-negative and finite"),
            ({"step_tolerance": math.inf}, "step_tolerance must be non-negative and finite"),
            ({"population": 0}, "population must be at least 4"),
            ({"population": 3}, "population must be at least 4"),
            ({"population": -1}, "option `population` must be a non-negative integer"),
            ({"population": 4.5}, "option `population` must be a non-negative integer"),
            ({"population": "many"}, "option `population` must be a non-negative integer"),
            ({"max_evaluations": 0}, "max_evaluations must be at least 7"),
            ({"max_evaluations": 6}, "max_evaluations must be at least 7"),
            ({"max_evaluations": 7, "return_mean": True}, "max_evaluations must be at least 8"),
            ({"max_evaluations": -1}, "option `max_evaluations` must be a non-negative integer"),
            ({"initial_step": "wide"}, "option `initial_step` must be a number"),
            ({"return_mean": "yes"}, "option `return_mean` must be a bool"),
            ({"seed": -1}, "option `seed` must be a non-negative integer"),
            ({"bounds": [(-1.0, 1.0)]}, "bounds"),
            ({"bounds": [(0.5, 1.0), (0.5, 1.0)]}, "outside"),
            ({"sigma0": 0.5}, f"unknown option `sigma0` .* expected one of {expected_names}"),
            ({"max_iterations": 10}, "unknown option `max_iterations`"),
            ({"gradient_tolerance": 1e-6}, "unknown option `gradient_tolerance`"),
            ({"constraints": []}, 'method "cma_es" does not take `constraints`; use "cobyla"'),
        ]
        for options, message in cases:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    run(sphere, [0.0, 0.0], **options)

    def test_empty_and_non_finite_start(self):
        with self.assertRaisesRegex(ValueError, "parameter|empty|at least one"):
            run(sphere, [])
        with self.assertRaisesRegex(ValueError, "finite"):
            run(sphere, [0.0, math.nan])

    def test_cma_es_options_refused_by_other_methods(self):
        with self.assertRaisesRegex(ValueError, "unknown option `population`"):
            qcore.minimize(sphere, [0.0, 0.0], method="nelder_mead", population=6)
        with self.assertRaisesRegex(ValueError, "unknown option `return_mean`"):
            qcore.minimize(sphere, [0.0, 0.0], method="spsa", return_mean=True)

    def test_non_finite_cost_raises_and_stops(self):
        for bad in (math.nan, math.inf):
            with self.subTest(bad=bad):
                calls = 0

                def fun(x):
                    nonlocal calls
                    calls += 1
                    return sphere(x) if calls < 9 else bad

                with self.assertRaisesRegex(ValueError, "finite"):
                    qcore.minimize(fun, [1.0, 1.0], method="cma_es")
                self.assertEqual(calls, 9)

    def test_exception_in_fun_propagates_unchanged(self):
        class Boom(Exception):
            pass

        raised = Boom("no shots left")
        calls = 0

        def fun(x):
            nonlocal calls
            calls += 1
            if calls == 9:
                raise raised
            return sphere(x)

        caught = None
        try:
            qcore.minimize(fun, [1.0, 1.0], method="cma_es")
        except Boom as e:
            caught = e
        self.assertIs(caught, raised)
        self.assertEqual(calls, 9)

    def test_bounds_refusal_and_unknown_method_name_cma_es(self):
        with self.assertRaisesRegex(ValueError, 'does not take `bounds`; .* or "cma_es"'):
            qcore.minimize(sphere, [0.0, 0.0], method="lbfgs", bounds=[(0.0, 1.0)] * 2)
        with self.assertRaisesRegex(ValueError, 'unknown method .* or "cma_es"'):
            qcore.minimize(sphere, [0.0, 0.0], method="CMA_ES")


if __name__ == "__main__":
    unittest.main()
