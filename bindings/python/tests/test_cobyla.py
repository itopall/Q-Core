"""COBYLA and its constraints through `qcore.minimize(..., method="cobyla")` (M29).

They mirror `crates/qcore-rt/tests/optimize_cobyla.rs` (`docs/cobyla-constraints.md`, D6
and "Tests"); the reference runs are SciPy 1.15.3's in `fixtures/scipy/cobyla.json`.
"""

import json
import math
import traceback
import unittest
import warnings
from pathlib import Path

import numpy as np
import qcore

ROOT = Path(__file__).resolve().parents[3]
FEASIBILITY = 2e-4  # the default `feasibility_tolerance`


# --- the fixture's functions, in the generator's arithmetic order ------------------


def quadratic2(x):
    a = x[0] - 1.0
    b = x[1] + 2.0
    return a * a + 4.0 * (b * b) + x[0] * x[1]


def coupled_quadratic4(x):
    value = 0.0
    for i in range(4):
        weight = i + 1.0
        d = x[i] - 0.5 * weight
        value += weight * (d * d)
    return value + 0.5 * x[0] * x[3]


def rosenbrock2(x):
    a = x[1] - x[0] * x[0]
    b = 1.0 - x[0]
    return 100.0 * (a * a) + b * b


def distance2(x):
    a = x[0] - 2.0
    b = x[1] - 1.0
    return a * a + b * b


def half_plane(x):
    return 1.0 - x[0] - x[1]


def unit_disc(x):
    return 1.0 - (x[0] * x[0] + x[1] * x[1])


FUNCTIONS = {
    "quadratic2": quadratic2,
    "coupled_quadratic4": coupled_quadratic4,
    "rosenbrock2": rosenbrock2,
    "distance2": distance2,
    "product2": lambda x: x[0] * x[1],
    "half_plane": half_plane,
    "minus_half_plane": lambda x: -half_plane(x),
    "unit_disc": unit_disc,
    "disc_1_5": lambda x: 1.5 - (x[0] * x[0] + x[1] * x[1]),
    "upper_half": lambda x: x[1],
}


def ineq(fun):
    return {"type": "ineq", "fun": fun}


def eq(fun):
    return {"type": "eq", "fun": fun}


def run(fun, x0, **options):
    """The result and every point `fun` was called at."""
    points = []

    def recorded(x):
        points.append(list(x))
        return fun(x)

    return qcore.minimize(recorded, x0, method="cobyla", **options), points


def precise(fun, x0, **options):
    return run(fun, x0, initial_radius=0.5, final_radius=1e-8, max_evaluations=5000, **options)


class ScipyTests(unittest.TestCase):
    def test_every_scipy_case_matches(self):
        with open(ROOT / "fixtures" / "scipy" / "cobyla.json") as f:
            cases = json.load(f)["cases"]
        self.assertEqual(len(cases), 11)
        reasons = {1: "radius_tolerance", 2: "max_evaluations"}
        for case in cases:
            with self.subTest(case=case["name"]):
                o = case["options"]
                options = {
                    "initial_radius": o["rhobeg"],
                    "final_radius": o["tol"],
                    "max_evaluations": o["maxiter"],
                    "feasibility_tolerance": o["catol"],
                    "constraints": [ineq(FUNCTIONS[c]) for c in case["constraints"]],
                }
                if case["bounds"] is not None:
                    options["bounds"] = [tuple(p) for p in case["bounds"]]
                r, points = run(FUNCTIONS[case["function"]], case["start"], **options)
                self.assertGreaterEqual(len(points), len(case["evaluations"]))
                for x, e in zip(points, case["evaluations"]):
                    np.testing.assert_allclose(x, e["x"], rtol=0, atol=1e-10)
                np.testing.assert_allclose(r.x, case["x"], rtol=0, atol=1e-8)
                self.assertEqual(r.evaluations, case["nfev"])
                self.assertEqual(r.reason, reasons[case["status"]])
                self.assertEqual(r.converged, case["status"] == 1)
                self.assertAlmostEqual(r.max_violation, case["maxcv"], delta=1e-8)


class MinimaTests(unittest.TestCase):
    """Constrained minima known in closed form."""

    def check(self, result, minimum):
        np.testing.assert_allclose(result.x, minimum, rtol=0, atol=1e-6)
        self.assertTrue(result.converged)
        self.assertEqual(result.reason, "radius_tolerance")
        self.assertIsInstance(result.max_violation, float)
        self.assertLessEqual(result.max_violation, FEASIBILITY)

    def test_inequalities_and_bounds(self):
        disc = np.array([2.0, 1.0]) / math.sqrt(5.0)
        start = [0.3, -0.2]
        self.check(precise(distance2, start, constraints=[ineq(half_plane)])[0], [1.0, 0.0])
        self.check(precise(distance2, start, constraints=[ineq(unit_disc)])[0], disc)
        self.check(precise(distance2, [3.0, 2.6], constraints=[ineq(unit_disc)])[0], disc)
        box = [(-0.25, 0.5), (None, 0.75)]
        self.check(precise(distance2, [0.1, -0.2], bounds=box)[0], [0.5, 0.75])

    def test_an_equality_binds_from_both_sides(self):
        def below(x):
            return (x[0] + 1.0) ** 2 + (x[1] + 1.0) ** 2

        line = [eq(half_plane)]
        self.check(precise(distance2, [0.3, -0.2], constraints=line)[0], [1.0, 0.0])
        self.check(precise(below, [0.3, -0.2], constraints=line)[0], [0.5, 0.5])

    def test_vqe_with_bounded_entanglement(self):
        hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
        ansatz = qcore.Circuit(2)
        ansatz.ry(qcore.Param(0), 0)
        ansatz.ry(qcore.Param(1), 1)
        ansatz.cx(0, 1)
        ansatz.ry(qcore.Param(2), 0)
        ansatz.ry(qcore.Param(3), 1)
        r, _ = run(
            lambda x: qcore.expectation(ansatz.bind(x), hamiltonian),
            [0.5, -0.5, 0.5, -0.5],
            initial_radius=0.5,
            bounds=[(-math.pi, math.pi)] * 4,
            constraints=[ineq(lambda x: 0.25 - (math.sin(x[0]) * math.cos(x[1])) ** 2)],
        )
        self.assertAlmostEqual(r.value, -1.375, delta=1e-6)
        self.assertTrue(r.converged)
        self.assertLessEqual(r.max_violation, FEASIBILITY)


class ConstraintFormTests(unittest.TestCase):
    """What `constraints` accepts, and that each form gives the same run."""

    def test_float_list_and_array_values_agree(self):
        expected, points = precise(distance2, [0.1, -0.2],
                                   constraints=[ineq(half_plane), ineq(lambda x: x[1])])
        for name, constraints in {
            "list": [ineq(lambda x: [half_plane(x), x[1]])],
            "tuple": ({"fun": lambda x: (half_plane(x), x[1]), "type": "ineq"},),
            "array": [ineq(lambda x: np.array([half_plane(x), x[1]]))],
            "one-element array": [ineq(lambda x: np.array([half_plane(x)])),
                                  ineq(lambda x: np.array(x[1]))],
            "NumPy scalar": [ineq(lambda x: np.float64(half_plane(x))), ineq(lambda x: x[1])],
            "an empty one": [ineq(lambda x: []), ineq(lambda x: [half_plane(x), x[1]])],
        }.items():
            with self.subTest(form=name):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    r, seen = precise(distance2, [0.1, -0.2], constraints=constraints)
                self.assertEqual([str(w.message) for w in caught], [])
                self.assertEqual(seen, points)
                self.assertEqual(r.max_violation, expected.max_violation)

    def test_no_constraints(self):
        plain, points = run(quadratic2, [0.3, -0.7])
        empty, seen = run(quadratic2, [0.3, -0.7], constraints=[])
        self.assertEqual(seen, points)
        self.assertEqual((plain.max_violation, empty.max_violation), (0.0, 0.0))

    def test_an_equality_is_two_inequalities(self):
        _, points = precise(distance2, [0.3, -0.2], constraints=[eq(half_plane)])
        _, by_hand = precise(distance2, [0.3, -0.2],
                             constraints=[ineq(half_plane), ineq(lambda x: -half_plane(x))])
        self.assertEqual(points, by_hand)

    def test_bounds_are_constraints_and_the_cost_leaves_the_box(self):
        r, points = precise(distance2, [0.1, -0.2], constraints=[ineq(unit_disc)],
                            bounds=[(-0.25, 0.5), (None, 0.75)])
        by_hand, seen = precise(distance2, [0.1, -0.2], constraints=[
            ineq(unit_disc),
            ineq(lambda x: x[0] - -0.25),
            ineq(lambda x: [0.5 - x[0], 0.75 - x[1]]),
        ])
        self.assertEqual(points, seen)
        self.assertEqual(list(r.x), list(by_hand.x))
        self.assertTrue(any(x[0] > 0.5 for x in points))


class FeasibilityTests(unittest.TestCase):
    def test_contradictory_constraints_are_infeasible(self):
        r, _ = precise(lambda x: x[0] ** 2, [0.2],
                       constraints=[ineq(lambda x: [x[0] - 1.0, -x[0]])])
        self.assertEqual(r.reason, "infeasible")
        self.assertFalse(r.converged)
        self.assertAlmostEqual(r.max_violation, 0.5, delta=1e-6)

    def test_a_violating_end_falls_back_to_a_feasible_point(self):
        coarse = {"initial_radius": 0.5, "final_radius": 0.05, "constraints": [ineq(unit_disc)]}
        r, _ = run(distance2, [0.0, 0.0], **coarse)
        self.assertEqual((r.reason, r.converged), ("radius_tolerance", False))
        self.assertEqual((list(r.x), r.value, r.max_violation), ([0.5, 0.5], 2.5, 0.0))
        r, _ = run(distance2, [0.0, 0.0], feasibility_tolerance=1e-2, **coarse)
        self.assertTrue(r.converged)
        self.assertAlmostEqual(r.max_violation, 5.0e-3, delta=1e-4)

    def test_no_feasible_evaluation_is_infeasible(self):
        r, points = run(distance2, [3.0, 2.6], initial_radius=0.5, final_radius=0.1,
                        constraints=[ineq(unit_disc)])
        self.assertEqual((r.reason, r.converged), ("infeasible", False))
        self.assertEqual(r.max_violation, min(-unit_disc(x) for x in points))

    def test_a_run_cut_by_the_limit(self):
        for limit in (3, 4, 5):
            r, points = run(distance2, [3.0, 2.6], initial_radius=0.5, max_evaluations=limit,
                            constraints=[ineq(unit_disc)])
            self.assertEqual((r.reason, r.converged), ("max_evaluations", False))
            self.assertEqual(r.evaluations, limit)
            self.assertEqual(r.max_violation, min(-unit_disc(x) for x in points))

    def test_rounding_errors(self):
        r, _ = run(lambda x: 1.5e308 if x[0] > 0.1 else -1.5e308, [0.0, 0.0])
        self.assertEqual((r.reason, r.converged, r.value), ("rounding_errors", False, -1.5e308))


class AccountingTests(unittest.TestCase):
    def test_requests_calls_and_shots(self):
        points, constrained = [], []

        def fun(x, request):
            self.assertEqual(request, qcore.Request())
            points.append(list(x))
            return qcore.Evaluation(distance2(x), shots=len(points))

        def disc(x):
            self.assertIsInstance(x, list)
            constrained.append(list(x))
            return unit_disc(x)

        r = qcore.minimize(fun, [0.3, -0.2], method="cobyla", pass_request=True,
                           initial_radius=0.5, constraints=[ineq(disc)])
        n = len(points)
        self.assertEqual(r.evaluations, n)
        self.assertEqual(r.evaluations, r.iterations + 2 + 1)
        self.assertEqual(constrained, points)
        self.assertEqual(r.shots, n * (n + 1) // 2)
        self.assertEqual(len(r.history), r.iterations + 1)
        self.assertTrue(all(h[2] is None for h in r.history))

    def test_defaults_are_the_documented_ones(self):
        constraints = [ineq(unit_disc)]
        _, points = run(distance2, [0.3, -0.2], constraints=constraints)
        _, spelled = run(distance2, [0.3, -0.2], constraints=constraints, initial_radius=1.0,
                         final_radius=1e-4, max_evaluations=1000, feasibility_tolerance=2e-4)
        self.assertEqual(points, spelled)

    def test_jac_defaults_to_false(self):
        self.assertTrue(run(distance2, [0.3, -0.2])[0].converged)
        with self.assertRaisesRegex(ValueError, "with jac=False, fun must return a float"):
            run(lambda x: (distance2(x), [0.0, 0.0]), [0.3, -0.2])
        # A gradient nobody asked for is ignored, even a wrong one.
        _, points = run(lambda x: (distance2(x), [math.nan] * 2), [0.3, -0.2], jac=True)
        self.assertEqual(points, run(distance2, [0.3, -0.2])[1])

    def test_other_methods_report_no_violation(self):
        def fun(x):
            return x[0] ** 2, [2.0 * x[0]]

        def second_order(x):
            return x[0] ** 2, [2.0 * x[0]], [[2.0]]

        def value(x):
            return x[0] ** 2

        for method, f, options in [
            ("gradient_descent", fun, {}),
            ("adam", fun, {}),
            ("lbfgs", fun, {}),
            ("lbfgs_b", fun, {"bounds": [(-2.0, 2.0)]}),
            ("spsa", value, {"max_iterations": 3}),
            ("nelder_mead", value, {}),
            ("cma_es", value, {}),
            ("qng", second_order, {}),
            ("newton", second_order, {}),
            ("newton_cg", second_order, {}),
            ("trust_ncg", second_order, {}),
            ("qnspsa", value, {"max_iterations": 3, "fidelity": lambda x, y: 1.0}),
        ]:
            with self.subTest(method=method):
                self.assertIsNone(qcore.minimize(f, [1.0], method=method, **options).max_violation)


class ErrorTests(unittest.TestCase):
    def test_options_out_of_range(self):
        for options, message in [
            ({"initial_radius": 0.0}, "initial_radius must be positive and finite"),
            ({"initial_radius": math.nan}, "initial_radius must be positive and finite"),
            ({"final_radius": 0.0}, "final_radius must be positive and finite"),
            ({"final_radius": 1.5}, "final_radius must be at most initial_radius"),
            ({"feasibility_tolerance": -1e-9}, "feasibility_tolerance must be non-negative"),
            ({"max_evaluations": 2}, "max_evaluations must be at least 3"),
            ({"max_evaluations": -1}, "`max_evaluations` must be a non-negative integer"),
            ({"initial_radius": "wide"}, "`initial_radius` must be a number"),
            ({"bounds": [(None, None)]}, "bounds"),
            ({"bounds": [(1.0, 2.0), (None, None)]}, "outside"),
            ({"rhobeg": 1.0}, "unknown option `rhobeg` .* expected one of initial_radius, "
             "final_radius, max_evaluations, feasibility_tolerance, bounds, constraints"),
        ]:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    run(distance2, [0.0, 0.0], **options)

    def test_malformed_constraints(self):
        def g(x):
            return x[0]

        shape = 'must be a list of {"type": "ineq" or "eq", "fun": callable} dictionaries'
        for constraints, message in [
            (None, shape),
            (g, shape),
            (ineq(g), shape),
            ([g], shape),
            ([{"fun": g}], shape),
            ([{"type": "ineq"}], shape),
            ([{"type": "ineq", "fun": 1.0}], shape),
            ([{"type": 1, "fun": g}], shape),
            ([{**ineq(g), 1: 2}], shape),
            ([{**ineq(g), "jac": g}], 'unknown key "jac"'),
            ([ineq(g), {**ineq(g), "args": ()}], 'unknown key "args"'),
            ([{"type": "le", "fun": g}], 'unknown type "le"'),
        ]:
            with self.subTest(constraints=constraints):
                with self.assertRaisesRegex(ValueError, message):
                    run(distance2, [0.0, 0.0], constraints=constraints)

    def test_every_other_method_refuses_constraints(self):
        for method in ("gradient_descent", "adam", "lbfgs", "spsa", "nelder_mead", "qng",
                       "newton", "newton_cg", "trust_ncg", "lbfgs_b", "icans", "qnspsa", "cma_es"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(
                    ValueError, f'method "{method}" does not take `constraints`; use "cobyla"'
                ):
                    qcore.minimize(distance2, [0.0, 0.0], method=method, constraints=[])

    def test_the_methods_with_bounds_and_all_methods_name_cobyla(self):
        with self.assertRaisesRegex(ValueError, 'does not take `bounds`; .*, "cobyla" or'):
            qcore.minimize(distance2, [0.0, 0.0], method="lbfgs", bounds=[(0.0, 1.0)] * 2)
        with self.assertRaisesRegex(ValueError, 'unknown method .*, "cobyla" or'):
            qcore.minimize(distance2, [0.0, 0.0], method="COBYLA")

    def test_values_that_misbehave(self):
        def after_two(good, bad):
            calls = []

            def g(x):
                calls.append(x)
                return good if len(calls) <= 2 else bad

            return g

        numbers = "a constraint's fun must return a float or a sequence of floats"
        for kind in (ineq, eq):
            for good, bad, message in [
                (1.0, math.nan, "constraint is not finite"),
                (1.0, math.inf, "constraint is not finite"),
                ([1.0], [1.0, 1.0], "constraint has 2 entries, expected 1"),
                ([1.0, 1.0], 1.0, "constraint has 1 entries, expected 2"),
                (1.0, None, numbers),
                (1.0, "1.0", numbers),
                ([1.0], [None], numbers),
                # An error value of the wrong length is still reported as itself.
                ([1.0, 1.0], None, numbers),
            ]:
                with self.subTest(kind=kind.__name__, good=good, bad=bad):
                    with self.assertRaisesRegex(ValueError, message):
                        run(distance2, [0.0, 0.0], constraints=[kind(after_two(good, bad))])

    def test_an_exception_in_a_constraint_propagates_unchanged(self):
        class Boom(Exception):
            pass

        for kind in (ineq, eq):
            for last in (1, 6):
                with self.subTest(kind=kind.__name__, last=last):
                    raised = Boom("from the constraint")
                    calls, costs, later = [], [], []

                    def g(x):
                        calls.append(x)
                        if len(calls) == last:
                            raise raised
                        return [1.0, 1.0]

                    def fun(x):
                        costs.append(x)
                        return distance2(x)

                    # Not `assertRaises`, which clears the traceback.
                    caught, functions = None, []
                    try:
                        qcore.minimize(fun, [0.0, 0.0], method="cobyla", constraints=[
                            kind(g) if kind is ineq else eq(lambda x: [0.0 * v for v in g(x)]),
                            ineq(lambda x: later.append(x) or 1.0),
                        ])
                    except Boom as e:
                        caught = e
                        functions = [f.name for f in traceback.extract_tb(e.__traceback__)]
                    self.assertIs(caught, raised)
                    self.assertEqual(functions[-1:], ["g"])
                    # The run stops there: no further call of the cost or a constraint.
                    self.assertEqual((len(calls), len(costs), len(later)), (last, last, last - 1))

    def test_an_exception_in_the_cost_propagates_unchanged(self):
        def fun(x):
            raise KeyError("from fun")

        with self.assertRaisesRegex(KeyError, "from fun"):
            qcore.minimize(fun, [0.0, 0.0], method="cobyla", constraints=[ineq(unit_disc)])


if __name__ == "__main__":
    unittest.main()
