"""Float variables, unary minus, bit indexing and loop-variable angles in Python (M21,
`docs/classical-extensions.md` D4): `Circuit.var(..., "float")`, `-x`, `/`, `u[k]`,
`expr.negate` / `expr.index`, `Circuit.store(v[k], ...)`, `Session.value` of a float, and
`qcore.LoopVar` in gate angles, checked against the unrolled circuit and Qiskit."""

import math
import unittest

import qcore
from qcore import expr
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import Parameter

METHODS = ("statevector", "mps", "density_matrix")


class FloatVariableTests(unittest.TestCase):
    def test_declaration_and_init(self):
        c = qcore.Circuit(1, 1)
        x = c.var("x", "float", 1.5)
        y = c.var("y", "float[64]")
        z = c.var("z", "float", 2)
        self.assertEqual((x.name, x.ty, x.init), ("x", "float[64]", 1.5))
        self.assertIsInstance(x.init, float)
        self.assertEqual((y.init, z.init), (0.0, 2.0))
        self.assertIsInstance(c.var("n", "uint[3]", 5).init, int)
        self.assertEqual(repr(x), 'Var("x", float[64], init=1.5)')

    def test_bad_declarations_are_value_errors(self):
        c = qcore.Circuit(1, 1)
        for name, ty, init, needle in (
            ("a", "float", True, "takes a float"),
            ("b", "float", "1.0", "takes a float"),
            ("c", "uint[3]", 1.5, "not a float"),
            ("d", "float[32]", 0.0, "classical type"),
            ("e", "float", math.nan, "does not fit"),
        ):
            with self.subTest(ty=ty, init=init), self.assertRaises(ValueError) as cm:
                c.var(name, ty, init)
            self.assertIn(needle, str(cm.exception))

    def test_float_arithmetic_runs_on_every_backend(self):
        # x = 1.5; x = -(x * 2.0) / 4.0 → -0.75; clbit 0 = (x < -0.5), clbit 1 = (x == -0.75).
        c = qcore.Circuit(1, 2)
        x = c.var("x", "float", 1.5)
        c.store(x, -(x * 2.0) / 4.0)
        c.store(0, x < -0.5)
        c.store(1, expr.equal(x, expr.negate(0.75)))
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(qcore.run(c, 5, seed=3, method=method), {"11": 5})

    def test_casts_between_float_and_uint(self):
        c = qcore.Circuit(1, 3)
        x = c.var("x", "float", 2.75)
        n = c.var("n", "uint[3]")
        c.store(n, expr.cast(x, "uint[3]"))  # truncates to 2
        c.store([0, 1, 2], n)
        self.assertEqual(qcore.run(c, 2, seed=0), {"010": 2})
        c2 = qcore.Circuit(1, 1)
        y = c2.var("y", "float")
        c2.store(y, expr.cast(5, "float") / 2.0)
        c2.store(0, y == 2.5)
        self.assertEqual(qcore.run(c2, 2, seed=0), {"1": 2})

    def test_float_and_uint_do_not_mix_without_a_cast(self):
        c = qcore.Circuit(1, 1)
        x = c.var("x", "float")
        with self.assertRaises(ValueError):
            c.store(x, x + 1)

    def test_negate_needs_a_float(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[3]", 1)
        with self.assertRaises(ValueError) as cm:
            c.store(n, -n)
        self.assertIn("only a float can be negated", str(cm.exception))
        self.assertEqual(repr(-n), "Expr(-var0)")
        self.assertEqual(repr(expr.negate(n)), "Expr(-var0)")

    def test_true_division_is_integer_division_on_uints(self):
        self.assertEqual(repr(expr.lift(7) / 2), repr(expr.lift(7) // 2))
        self.assertEqual(repr(1.0 / expr.lift(2.0)), "Expr((1.0 // 2.0))")


class IndexTests(unittest.TestCase):
    def test_reading_and_writing_one_bit(self):
        # u = 0b101; c0 = u[0], c1 = u[1], c2 = u[k] with k = 2; then u[1] = true, u[0] = false.
        c = qcore.Circuit(1, 5)
        u = c.var("u", "uint[3]", 5)
        k = c.var("k", "uint[2]", 2)
        c.store(0, u[0])
        c.store(1, expr.index(u, 1))
        c.store(2, u[k])
        c.store(u[1], True)
        c.store(u[expr.lift(0)], False)
        c.store([3, 4], expr.cast(u >> 1, "uint[2]"))
        for method in METHODS:
            with self.subTest(method=method):
                # u is now 0b110: bits 1..2 into clbits 3..4 = 0b11.
                self.assertEqual(qcore.run(c, 3, seed=1, method=method), {"11101": 3})

    def test_index_refusals(self):
        c = qcore.Circuit(1, 2)
        u = c.var("u", "uint[3]")
        x = c.var("x", "float")
        with self.assertRaises(ValueError):
            c.store(0, u[3])  # past the width
        with self.assertRaises(ValueError):
            c.store(0, x[0])  # not a uint
        with self.assertRaises(ValueError) as cm:
            c.store((u + 1)[0], True)
        self.assertIn("needs a Var", str(cm.exception))
        with self.assertRaises(TypeError):
            list(u)

    def test_a_computed_index_past_the_width_fails_the_run(self):
        c = qcore.Circuit(1, 1)
        u = c.var("u", "uint[3]")
        k = c.var("k", "uint[3]", 6)
        c.store(0, u[k])
        with self.assertRaises(ValueError):
            qcore.run(c, 1, seed=0)


class SessionFloatTests(unittest.TestCase):
    def test_value_and_set_value_of_a_float(self):
        template = qcore.Circuit(1, 1)
        x = template.var("x", "float", 0.5)
        session = qcore.Session(1, seed=0)
        session.share(template)
        step = qcore.Circuit(1, 1)
        step.var("x", "float", 0.5)
        sx = session.circuit().vars[0]
        self.assertEqual(session.value(sx), 0.5)
        self.assertIsInstance(session.value(sx), float)
        session.set_value(sx, -2.25)
        self.assertEqual(session.value(sx), -2.25)
        with self.assertRaises(ValueError):
            session.set_value(sx, True)
        self.assertEqual(x.init, 0.5)


def unrolled(values, angle):
    """The circuit a loop over `values` of `ry(angle(v), 0)` unrolls to, inside a
    one-iteration `for` so that sampling takes the same path as a loop."""
    c = qcore.Circuit(1, 1)
    body = c.body(loop_body=True)
    for v in values:
        body.ry(angle(v), 0)
    c.for_loop(range(1), body)
    c.measure(0, 0)
    return c


def outcomes(circuit):
    return qcore.outcome_average(circuit)[1]


class LoopVarTests(unittest.TestCase):
    def assert_same_outcomes(self, a, b):
        p, q = outcomes(a), outcomes(b)
        self.assertEqual(p.keys(), q.keys())
        for key in p:
            self.assertAlmostEqual(p[key], q[key], delta=1e-12)

    def test_construction_and_arithmetic(self):
        lv = qcore.LoopVar()
        self.assertEqual((lv.up, lv.coeff, lv.offset), (0, 1.0, 0.0))
        a = 0.1 + 0.3 * lv
        self.assertEqual((a.up, a.coeff, a.offset), (0, 0.3, 0.1))
        b = -(2.0 * (qcore.LoopVar(1) - 0.5))
        self.assertEqual((b.up, b.coeff, b.offset), (1, -2.0, 1.0))
        c = 1.0 - qcore.LoopVar()
        self.assertEqual((c.coeff, c.offset), (-1.0, 1.0))
        self.assertEqual(repr(a), "LoopVar(up=0, coeff=0.3, offset=0.1)")

    def test_a_loop_angle_runs_as_the_unrolled_circuit(self):
        values = range(1, 8, 2)
        c = qcore.Circuit(1, 1)
        body = c.body(loop_body=True)
        body.ry(0.1 + 0.3 * qcore.LoopVar(), 0)
        c.for_loop(values, body)
        c.measure(0, 0)
        reference = unrolled(values, lambda v: 0.1 + 0.3 * v)
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(
                    qcore.run(c, 500, seed=11, method=method),
                    qcore.run(reference, 500, seed=11, method=method),
                )
        self.assert_same_outcomes(c, reference)

    def test_nested_loops_read_the_outer_value_with_up(self):
        c = qcore.Circuit(1, 1)
        inner = c.body(loop_body=True)
        inner.rz(0.2 * qcore.LoopVar(0), 0)
        inner.ry(0.5 * qcore.LoopVar(1) + 0.05, 0)
        outer = c.body(loop_body=True)
        outer.h(0)
        outer.for_loop(range(2), inner)
        c.for_loop(range(3), outer)
        c.measure(0, 0)
        ref = qcore.Circuit(1, 1)
        for i in range(3):
            ref.h(0)
            for j in range(2):
                ref.rz(0.2 * j, 0)
                ref.ry(0.5 * i + 0.05, 0)
        ref.measure(0, 0)
        self.assert_same_outcomes(c, ref)

    def test_out_of_scope_loop_vars_are_refused(self):
        c = qcore.Circuit(1, 1)
        with self.assertRaises(ValueError):
            c.ry(qcore.LoopVar(), 0)
        body = c.body(loop_body=True)
        body.ry(qcore.LoopVar(1), 0)  # a body alone accepts any depth
        with self.assertRaises(ValueError):
            c.for_loop(range(2), body)
        while_body = c.body(loop_body=True)
        while_body.ry(qcore.LoopVar(), 0)
        while_body.break_loop()
        with self.assertRaises(ValueError):
            c.while_loop((0, 0), while_body)  # a while loop has no loop value

    def test_a_param_and_a_loop_var_in_one_loop(self):
        c = qcore.Circuit(1, 1)
        body = c.body(loop_body=True)
        body.rx(qcore.Param(0), 0)
        body.rx(0.25 * qcore.LoopVar(), 0)
        c.for_loop(range(3), body)
        c.measure(0, 0)
        bound = c.bind([0.4])
        ref = qcore.Circuit(1, 1)
        for v in range(3):
            ref.rx(0.4, 0)
            ref.rx(0.25 * v, 0)
        ref.measure(0, 0)
        self.assert_same_outcomes(bound, ref)

    def test_the_stabilizer_backend_refuses_loop_angles(self):
        c = qcore.Circuit(1, 1)
        body = c.body(loop_body=True)
        body.rz(math.pi / 2 * qcore.LoopVar(), 0)
        c.for_loop(range(2), body)
        with self.assertRaises(ValueError):
            qcore.run(c, 1, seed=0, method="stabilizer")


class QasmTests(unittest.TestCase):
    def test_float_index_and_loop_programs_round_trip(self):
        c = qcore.Circuit(1, 2)
        half = c.var("half", "float", 0.25)
        u = c.var("u", "uint[2]", 2)
        body = c.body(loop_body=True)
        body.ry(half.init + 0.5 * qcore.LoopVar(), 0)
        c.for_loop(range(3), body)
        c.store(half, -half / 2.0)
        c.store(u[0], u[1])
        c.measure(0, 0)
        c.store(1, u[0])
        text = c.to_qasm3()
        self.assertIn("float[64] half;", text)
        self.assertIn("for int _loop_i_0 in [0:2]", text)
        self.assertIn("ry(0.25 + 0.5*_loop_i_0) q[0];", text)
        back = qcore.from_qasm3(text)
        self.assertEqual(back.to_qasm3(), text)
        self.assertEqual(qcore.run(back, 200, seed=4), qcore.run(c, 200, seed=4))

    def test_infinite_floats_round_trip_as_inf(self):
        c = qcore.Circuit(1, 1)
        big = c.var("big", "float", math.inf)
        c.store(big, big + -math.inf)
        text = c.to_qasm3()
        self.assertIn("big = inf;\nbig = big + -inf;\n", text)
        back = qcore.from_qasm3(text)
        self.assertEqual(back.vars[0].init, math.inf)
        self.assertEqual(back.to_qasm3(), text)
        qc = QuantumCircuit(1, 1)
        qc.add_var("x", -math.inf)
        self.assertIn("x_0 = -inf;", qasm3.dumps(qc))
        self.assertEqual(qcore.from_qasm3(qasm3.dumps(qc)).vars[0].init, -math.inf)

    def test_qiskit_loop_parameter_text_runs_as_loop_var(self):
        theta = Parameter("i")
        qc = QuantumCircuit(1, 1)
        with qc.for_loop(range(4), loop_parameter=theta):
            qc.ry(0.1 + 0.3 * theta, 0)
        qc.measure(0, 0)
        circuit = qcore.from_qasm3(qasm3.dumps(qc))
        reference = unrolled(range(4), lambda v: 0.1 + 0.3 * v)
        self.assertAlmostEqual(outcomes(circuit)["1"], outcomes(reference)["1"], delta=1e-12)
        self.assertEqual(qcore.run(circuit, 500, seed=8), qcore.run(reference, 500, seed=8))


if __name__ == "__main__":
    unittest.main()
