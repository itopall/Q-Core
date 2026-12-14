"""Classical state shared across `Session.apply` calls (M16, `docs/session-state.md`
D2, D3, D5, D7): `Session.share`, `Session.circuit`, `register` / `set_register`,
`value` / `set_value`, split-vs-whole equivalence, circuit matching, failed calls, and
unchanged behaviour for unshared sessions and `measure` / `reset`."""

import unittest

import numpy as np
import qcore
from qcore import expr

METHODS = ("statevector", "mps", "density_matrix", "stabilizer")


def _session_state(session, method):
    if method == "density_matrix":
        return session.density_matrix()
    return session.statevector()


def _teleportation_ops():
    """Clifford teleportation of `S H |0>` from q0 to q2, followed by `H` and measure."""

    def if_x(c):
        body = c.body()
        body.x(2)
        c.if_else((1, True), body)

    def if_z(c):
        body = c.body()
        body.z(2)
        c.if_else((0, True), body)

    return [
        lambda c: c.h(0),
        lambda c: c.s(0),
        lambda c: c.h(1),
        lambda c: c.cx(1, 2),
        lambda c: c.cx(0, 1),
        lambda c: c.h(0),
        lambda c: c.measure(0, 0),
        lambda c: c.measure(1, 1),
        if_x,
        if_z,
        lambda c: c.h(2),
        lambda c: c.measure(2, 2),
    ]


def _counter_ops(counter_var, limit=3):
    """Flip qubit 0 `limit` times in a `while` loop on `counter_var`, then measure q0
    into clbit 0 and store `counter_var == limit` into clbit 1."""

    def loop(c):
        body = c.body()
        body.x(0)
        body.store(counter_var, counter_var + 1)
        c.while_loop(counter_var < limit, body)

    return [
        loop,
        lambda c: c.measure(0, 0),
        lambda c: c.store(1, expr.equal(counter_var, limit)),
    ]


class SplitEqualsWhole(unittest.TestCase):
    def _assert_split_matches_whole(self, num_qubits, template, ops):
        for method in METHODS:
            for seed in range(5):
                whole = qcore.Session(num_qubits, seed=seed, method=method)
                whole.share(template)
                full = whole.circuit()
                for op in ops:
                    op(full)
                whole.apply(full)
                expected_reg = whole.register
                expected_vals = [whole.value(v) for v in template.vars]
                expected_state = _session_state(whole, method)

                for cut in range(1, len(ops)):
                    with self.subTest(method=method, seed=seed, cut=cut):
                        split = qcore.Session(num_qubits, seed=seed, method=method)
                        split.share(template)
                        first = split.circuit()
                        for op in ops[:cut]:
                            op(first)
                        split.apply(first)

                        second = split.circuit()
                        for op in ops[cut:]:
                            op(second)
                        split.apply(second)

                        self.assertEqual(split.register, expected_reg)
                        self.assertEqual(
                            [split.value(v) for v in template.vars],
                            expected_vals,
                        )
                        np.testing.assert_allclose(
                            _session_state(split, method),
                            expected_state,
                            atol=1e-12,
                            rtol=0,
                        )

    def test_teleportation_split_matches_whole(self):
        template = qcore.Circuit(3, 3)
        self._assert_split_matches_whole(3, template, _teleportation_ops())

    def test_counter_loop_split_matches_whole(self):
        template = qcore.Circuit(1, 2)
        n = template.var("n", "uint[3]")
        self._assert_split_matches_whole(1, template, _counter_ops(n, limit=3))


class Matching(unittest.TestCase):
    def _shared_session(self):
        template = qcore.Circuit(2, 3)
        a = template.var("a", "uint[4]", 2)
        b = template.var("b", "bool", True)
        session = qcore.Session(2, seed=7)
        session.share(template)
        session.set_register([True, False, True])
        return session, a, b

    def test_fewer_clbits_accepted_and_trailing_clbits_untouched(self):
        session, _, _ = self._shared_session()
        c = qcore.Circuit(2, 2)
        c.x(1)
        c.measure(1, 1)
        out = session.apply(c)
        self.assertEqual(out, [True, True])
        self.assertEqual(session.register, [True, True, True])

    def test_variable_prefix_accepted_and_trailing_vars_untouched(self):
        session, a, b = self._shared_session()
        prefix = qcore.Circuit(2, 1)
        a_prefix = prefix.var("a", "uint[4]", 2)
        prefix.store(a_prefix, a_prefix + 5)
        out = session.apply(prefix)
        self.assertEqual(out, [True])
        self.assertEqual(session.value(a), 7)
        self.assertEqual(session.value(b), 1)
        self.assertEqual(session.register, [True, False, True])

    def test_no_clbits_and_no_vars_always_applies(self):
        session, a, b = self._shared_session()
        c = qcore.Circuit(2)
        c.x(0)
        self.assertEqual(session.apply(c), [])
        np.testing.assert_allclose(session.probabilities(), [0.0, 1.0, 0.0, 0.0], atol=1e-12)
        self.assertEqual(session.register, [True, False, True])
        self.assertEqual(session.value(a), 2)
        self.assertEqual(session.value(b), 1)

    def test_apply_with_qubits_reads_and_writes_the_shared_state(self):
        # `qubits` maps qubits only: the narrow circuit's clbit 0 is shared clbit 0.
        session = qcore.Session(3, seed=0)
        session.share(clbits=2)
        session.set_register([False, True])
        c = qcore.Circuit(1, 2)
        flip = c.body()
        flip.x(0)
        c.if_else((1, True), flip)  # reads the carried clbit 1
        c.measure(0, 0)
        self.assertEqual(session.apply(c, qubits=[2]), [True, True])
        self.assertEqual(session.register, [True, True])
        self.assertAlmostEqual(session.probability(2), 1.0, places=12)
        self.assertAlmostEqual(session.probability(0), 0.0, places=12)

    def test_mismatched_circuits_raise_and_leave_state_unchanged(self):
        session, a, b = self._shared_session()
        prep = qcore.Circuit(2)
        prep.h(0)
        session.apply(prep)
        probs_before = session.probabilities().copy()
        reg_before = list(session.register)

        # Mismatched variable name.
        bad_name = qcore.Circuit(2, 1)
        bad_name.var("other", "uint[4]", 2)
        bad_name.x(0)

        # Mismatched variable type.
        bad_type = qcore.Circuit(2, 1)
        bad_type.var("a", "uint[3]", 2)
        bad_type.x(0)

        # Mismatched initial value.
        bad_init = qcore.Circuit(2, 1)
        bad_init.var("a", "uint[4]", 0)
        bad_init.x(0)

        # Mismatched declaration order.
        bad_order = qcore.Circuit(2, 1)
        bad_order.var("b", "bool", True)
        bad_order.var("a", "uint[4]", 2)
        bad_order.x(0)

        # More clbits than shared.
        too_many_clbits = qcore.Circuit(2, 4)
        too_many_clbits.x(0)

        cases = [
            ("name", bad_name),
            ("type", bad_type),
            ("init", bad_init),
            ("order", bad_order),
            ("clbits", too_many_clbits),
        ]
        for label, bad in cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    session.apply(bad)
                np.testing.assert_allclose(session.probabilities(), probs_before, atol=1e-12)
                self.assertEqual(session.register, reg_before)
                self.assertEqual(session.value(a), 2)
                self.assertEqual(session.value(b), 1)


class Accessors(unittest.TestCase):
    def test_register_round_trip_and_wrong_length(self):
        session = qcore.Session(2, seed=0)
        session.share(clbits=3)
        self.assertEqual(session.register, [False, False, False])
        session.set_register([True, False, True])
        self.assertEqual(session.register, [True, False, True])

        for bad in ([], [True, False], [True, False, True, False]):
            with self.subTest(bits=bad), self.assertRaises(ValueError):
                session.set_register(bad)
        self.assertEqual(session.register, [True, False, True])

    def test_value_round_trip_and_out_of_range(self):
        template = qcore.Circuit(1, 1)
        u = template.var("u", "uint[2]", 1)
        flag = template.var("flag", "bool", False)
        session = qcore.Session(1, seed=0)
        session.share(template)

        self.assertEqual(session.value(u), 1)
        self.assertEqual(session.value(flag), 0)

        session.set_value(u, 3)
        session.set_value(flag, True)
        self.assertEqual(session.value(u), 3)
        self.assertEqual(session.value(flag), 1)

        with self.assertRaises(ValueError):
            session.set_value(u, 4)
        with self.assertRaises(ValueError):
            session.set_value(flag, 2)
        self.assertEqual(session.value(u), 3)
        self.assertEqual(session.value(flag), 1)

    def test_foreign_var_and_before_share_raise(self):
        other = qcore.Circuit(1, 1)
        foreign = other.var("foreign", "uint[2]")

        session = qcore.Session(1, seed=0)
        with self.assertRaises(ValueError):
            session.value(foreign)
        with self.assertRaises(ValueError):
            session.set_value(foreign, 1)

        template = qcore.Circuit(1, 1)
        u = template.var("u", "uint[2]")
        session.share(template)
        with self.assertRaises(ValueError):
            session.value(foreign)
        with self.assertRaises(ValueError):
            session.set_value(foreign, 1)
        self.assertEqual(session.value(u), 0)

    def test_share_arguments_and_replacement(self):
        template = qcore.Circuit(3, 2)
        n = template.var("n", "uint[3]", 2)

        session = qcore.Session(2, seed=0)
        with self.assertRaises(ValueError):
            session.share()
        with self.assertRaises(ValueError):
            session.share(template, clbits=2)

        session.share(clbits=3)
        self.assertEqual(session.register, [False, False, False])
        self.assertEqual(session.circuit().vars, [])
        self.assertEqual(session.circuit().num_clbits, 3)

        session.set_register([True, True, True])
        session.share(template)
        self.assertEqual(session.register, [False, False])
        self.assertEqual(session.value(n), 2)

        # Replacing again drops the old variable and resets the register.
        session.set_value(n, 5)
        session.set_register([True, False])
        replacement = qcore.Circuit(1, 1)
        m = replacement.var("m", "bool", True)
        session.share(replacement)
        self.assertEqual(session.register, [False])
        self.assertEqual(session.value(m), 1)
        with self.assertRaises(ValueError):
            session.value(n)

    def test_circuit_matches_session_width_and_shared_declarations(self):
        template = qcore.Circuit(1, 4)
        template.var("count", "uint[3]", 1)
        template.var("done", "bool", True)

        session = qcore.Session(3, seed=0)
        session.share(template)
        c = session.circuit()
        self.assertEqual(c.num_qubits, 3)
        self.assertEqual(c.num_clbits, 4)
        self.assertEqual(len(c), 0)
        self.assertEqual([v.name for v in c.vars], ["count", "done"])
        self.assertEqual([(v.ty, v.init) for v in c.vars], [("uint[3]", 1), ("bool", 1)])

    def test_set_register_and_set_value_steer_next_call_conditions(self):
        template = qcore.Circuit(2, 2)
        threshold = template.var("threshold", "uint[3]", 0)
        session = qcore.Session(2, seed=0)
        session.share(template)

        session.set_register([True, False])
        c1 = session.circuit()
        flip0 = c1.body()
        flip0.x(0)
        c1.if_else((0, True), flip0)
        session.apply(c1)
        self.assertAlmostEqual(session.probability(0), 1.0, places=12)
        self.assertAlmostEqual(session.probability(1), 0.0, places=12)

        session.set_value(threshold, 5)
        c2 = session.circuit()
        flip1 = c2.body()
        flip1.x(1)
        c2.if_else(threshold == 5, flip1)
        session.apply(c2)
        self.assertAlmostEqual(session.probability(1), 1.0, places=12)


class FailedCallKeepsState(unittest.TestCase):
    def test_division_by_zero_leaves_shared_state_unchanged(self):
        template = qcore.Circuit(1, 2)
        v = template.var("v", "uint[3]", 1)

        for method in METHODS:
            with self.subTest(method=method):
                session = qcore.Session(1, seed=3, method=method)
                session.share(template)
                session.set_register([False, True])
                session.set_value(v, 5)

                c = session.circuit()
                c.x(0)
                c.measure(0, 0)  # would flip clbit 0 to True
                c.store(v, 2)  # would change v to 2
                c.store(v, v // (v - v))  # fails with division by zero

                with self.assertRaises(ValueError):
                    session.apply(c)
                self.assertEqual(session.register, [False, True])
                self.assertEqual(session.value(v), 5)

    def test_loop_limit_leaves_shared_state_unchanged(self):
        template = qcore.Circuit(1, 2)
        v = template.var("v", "uint[4]", 0)

        for method in METHODS:
            with self.subTest(method=method):
                session = qcore.Session(1, seed=3, method=method)
                session.share(template)
                session.set_register([True, False])
                session.set_value(v, 3)

                c = session.circuit()
                c.x(0)
                c.measure(0, 1)
                body = c.body(loop_body=True)
                body.store(v, v + 1)
                c.while_loop(expr.logic_not(False), body)

                with self.assertRaises(ValueError):
                    session.apply(c)
                self.assertEqual(session.register, [True, False])
                self.assertEqual(session.value(v), 3)


class UnsharedSessionsUnchanged(unittest.TestCase):
    def test_without_share_defaults_and_variables_reset_each_apply(self):
        session = qcore.Session(1, seed=1)
        self.assertEqual(session.register, [])
        empty = session.circuit()
        self.assertEqual(empty.num_qubits, 1)
        self.assertEqual(empty.num_clbits, 0)
        self.assertEqual(empty.vars, [])

        c = qcore.Circuit(1, 2)
        n = c.var("n", "uint[3]")
        for op in _counter_ops(n, limit=3):
            op(c)
        for flipped in (True, False, True):
            self.assertEqual(session.apply(c), [flipped, True])

    def test_measure_and_reset_leave_shared_register_unchanged(self):
        template = qcore.Circuit(1, 2)
        n = template.var("n", "uint[3]", 4)
        session = qcore.Session(1, seed=0)
        session.share(template)
        session.set_register([True, False])

        prep = qcore.Circuit(1)
        prep.x(0)
        session.apply(prep)

        self.assertTrue(session.measure(0))
        self.assertEqual(session.register, [True, False])
        self.assertEqual(session.value(n), 4)

        session.reset(0)
        self.assertAlmostEqual(session.probability(0), 0.0, places=12)
        self.assertEqual(session.register, [True, False])
        self.assertEqual(session.value(n), 4)


if __name__ == "__main__":
    unittest.main()
