"""Classical variables and expressions in Python (M15, `docs/classical-variables.md` D4):
`Circuit.var`, `Var` / `Expr` and their operators, `Circuit.store`, expression conditions
and `switch` values, bodies that share the variables, and the same programs through
OpenQASM 3 and Qiskit."""

import unittest

import qcore
from qcore import expr
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import ClassicalRegister, QuantumRegister
from qiskit.circuit.classical import expr as qexpr, types

METHODS = ("statevector", "mps", "density_matrix", "stabilizer")


def counter_circuit(limit=3):
    """Flip qubit 0 `limit` times with a counter-driven `while`, then record the counter's
    state in clbits: `[flipped, counter == limit]`."""
    c = qcore.Circuit(1, 2)
    n = c.var("n", "uint[3]")
    body = c.body()
    body.x(0)
    body.store(n, n + 1)
    c.while_loop(n < limit, body)
    c.measure(0, 0)
    c.store(1, expr.equal(n, limit))
    return c, n


class DeclarationTests(unittest.TestCase):
    def test_var_describes_its_declaration(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[4]", 9)
        f = c.var("f", "bool", True)
        self.assertEqual((n.name, n.ty, n.init), ("n", "uint[4]", 9))
        self.assertEqual((f.name, f.ty, f.init), ("f", "bool", 1))
        self.assertIsInstance(n, qcore.Expr)
        self.assertEqual([(v.name, v.ty, v.init) for v in c.vars], [("n", "uint[4]", 9), ("f", "bool", 1)])
        self.assertEqual(c.vars[0].name, "n")
        self.assertIn("n", repr(n))

    def test_bad_declarations_are_value_errors(self):
        c = qcore.Circuit(1, 1)
        for ty in ("uint[0]", "uint[65]", "uint", "int", "float[32]", "uint[x]", "Bool", "uint[4"):
            with self.subTest(ty=ty), self.assertRaises(ValueError):
                c.var("v", ty)
        c.var("n", "uint[2]")
        with self.assertRaises(ValueError):
            c.var("n", "bool")
        with self.assertRaises(ValueError):
            c.var("big", "uint[2]", 4)
        with self.assertRaises(ValueError):
            c.var("flag", "bool", 2)
        with self.assertRaises(OverflowError):
            c.var("neg", "uint[2]", -1)

    def test_classes_are_not_built_directly(self):
        with self.assertRaises(TypeError):
            qcore.Expr()
        with self.assertRaises(TypeError):
            qcore.Var()
        self.assertIs(qcore.expr, qcore.Expr)


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        self.c = qcore.Circuit(1, 3)
        self.a = self.c.var("a", "uint[4]")
        self.b = self.c.var("b", "uint[4]")
        self.f = self.c.var("f", "bool")
        self.g = self.c.var("g", "bool")

    def text(self, target, value):
        """OpenQASM 3 text of `target = value;`: equal texts are equal expressions."""
        c = qcore.Circuit(1, 3)
        for v in self.c.vars:
            c.var(v.name, v.ty, v.init)
        c.x(0)
        c.store(c.vars[[v.name for v in c.vars].index(target)], value)
        return [line for line in c.to_qasm3().splitlines() if line.startswith(f"{target} =")][-1]

    def test_operators_build_the_constructors_expressions(self):
        a, b, f, g = self.a, self.b, self.f, self.g
        same = [
            ("a", a & b, expr.bit_and(a, b)),
            ("a", a | b, expr.bit_or(a, b)),
            ("a", a ^ b, expr.bit_xor(a, b)),
            ("a", a << 1, expr.shift_left(a, 1)),
            ("a", a >> b, expr.shift_right(a, b)),
            ("a", a + 1, expr.add(a, 1)),
            ("a", a - b, expr.sub(a, b)),
            ("a", a * 3, expr.mul(a, 3)),
            ("a", a // b, expr.div(a, b)),
            ("a", ~a, expr.bit_not(a)),
            ("f", a < b, expr.less(a, b)),
            ("f", a <= 2, expr.less_equal(a, 2)),
            ("f", a > b, expr.greater(a, b)),
            ("f", a >= 2, expr.greater_equal(a, 2)),
            ("f", f & g, expr.bit_and(f, g)),
            ("f", f | True, expr.bit_or(f, True)),
            ("f", f ^ g, expr.bit_xor(f, g)),
            ("f", ~f, expr.bit_not(f)),
            ("f", a == b, expr.equal(a, b)),
            ("f", a != 5, expr.not_equal(a, 5)),
            ("f", f == g, expr.equal(f, g)),
            ("f", expr.logic_and(f, a), expr.logic_and(f, a)),
            ("f", expr.logic_or(f, g), expr.logic_or(f, g)),
            ("f", expr.logic_not(a), expr.logic_not(a)),
        ]
        for target, built, constructed in same:
            with self.subTest(repr(built)):
                self.assertEqual(self.text(target, built), self.text(target, constructed))
                self.assertEqual(repr(built), repr(constructed))

    def test_reflected_operators_keep_the_order(self):
        a = self.a
        self.assertEqual(self.text("a", 1 + a), "a = 1 + a;")
        self.assertEqual(self.text("a", 9 - a), "a = 9 - a;")
        self.assertEqual(self.text("a", 2 * a), "a = 2 * a;")
        self.assertEqual(self.text("a", 12 // a), "a = 12 / a;")
        self.assertEqual(self.text("a", 1 << a), "a = 1 << a;")
        self.assertEqual(self.text("a", 8 >> a), "a = 8 >> a;")
        self.assertEqual(self.text("a", 3 & a), "a = 3 & a;")
        self.assertEqual(self.text("f", 3 < a), "f = a > 3;")  # Python reflects the comparison

    def test_precedence_comes_from_python_and_is_written_with_few_parentheses(self):
        a, b = self.a, self.b
        self.assertEqual(self.text("a", (a + b) * 2), "a = (a + b) * 2;")
        self.assertEqual(self.text("a", a + b * 2), "a = a + b * 2;")
        self.assertEqual(self.text("a", a - (b - 1)), "a = a - (b - 1);")
        # Python tries a subclass's reflected comparison first: `expr == var` is `var == expr`.
        self.assertEqual(self.text("f", (a < b) == self.f), "f = f == a < b;")

    def test_clbits_registers_literals_and_casts(self):
        c = qcore.Circuit(1, 3)
        a = c.var("a", "uint[4]")
        f = c.var("f", "bool")
        c.x(0)
        c.store(f, expr.clbit(1) & f)
        c.store(a, expr.cast(expr.register([0, 1, 2]), "uint[4]") + expr.lift(1, "uint[4]"))
        c.store(f, expr.cast(a, "bool"))
        c.store(a, expr.cast(f, "uint[4]"))
        lines = c.to_qasm3().splitlines()
        for line in ("f = c[1] & f;", "a = uint[4](c) + uint[4](1);", "f = bool(a);", "a = uint[4](f);"):
            self.assertIn(line, lines)
        self.assertEqual(repr(expr.lift(7)), "Expr(7)")
        with self.assertRaises(ValueError):
            expr.lift(True, "uint[2]")
        with self.assertRaises(ValueError):
            expr.lift(5, "bool")
        with self.assertRaises(ValueError):
            expr.cast(a, "int")

    def test_comparisons_build_expressions_and_have_no_truth_value(self):
        a, b = self.a, self.b
        self.assertEqual(repr(a == b), "Expr((var0 == var1))")
        self.assertEqual(repr(a != 2), "Expr((var0 != 2))")
        self.assertEqual(repr(a + 1), repr(a + 1))
        self.assertNotEqual(repr(a + 1), repr(a + 2))
        for expression in (a < b, a + 1, a, a == b, a != b):
            with self.subTest(repr(expression)), self.assertRaises(TypeError):
                bool(expression)
        with self.assertRaises(TypeError):
            (a < b) and (b < 3)
        with self.assertRaises(TypeError):
            a in [b]
        with self.assertRaises(TypeError):
            hash(a)
        # A Python float is a float literal (M21); a uint and a float do not mix, which the
        # circuit refuses when the expression reaches it.
        self.assertEqual(repr(1.5 + a), "Expr((1.5 + var0))")
        self.assertEqual(repr(a + 1.5), "Expr((var0 + 1.5))")
        with self.assertRaises(TypeError):
            a + "x"

    def test_literals_must_be_non_negative_and_fit_64_bits(self):
        with self.assertRaises(ValueError):
            expr.add(self.a, -1)
        with self.assertRaises(ValueError):
            expr.add(self.a, 2**64)
        self.assertEqual(repr(expr.lift(2**64 - 1)), "Expr(18446744073709551615)")

    def test_repr_is_readable(self):
        self.assertEqual(repr(self.a + 1), "Expr((var0 + 1))")
        self.assertEqual(repr(expr.clbit(2) | ~self.f), "Expr((clbit2 | ~var2))")
        self.assertEqual(repr(expr.cast(expr.register([0, 1]), "uint[3]")), "Expr(uint[3](register[0, 1]))")

    def test_type_errors_surface_when_the_expression_reaches_the_circuit(self):
        a, f = self.a, self.f
        mixed = a & f  # building it is fine; Qiskit refuses a bit op on a bool and a uint
        c = self.c
        with self.assertRaises(ValueError):
            c.store(a, mixed)
        with self.assertRaises(ValueError):
            c.store(a, a < 2)  # a bool needs a cast
        with self.assertRaises(ValueError):
            c.store(f, a + 1)
        with self.assertRaises(ValueError):
            c.store(a, 99)  # literal wider than the target
        with self.assertRaises(ValueError):
            c.store(a, f + f)
        with self.assertRaises(ValueError):
            c.store(a, a + 1.5)  # a uint and a float do not mix without a cast
        c.store(a, a + 15)  # a literal that fits widens to the variable's type
        c.store(f, a < 2)


class StoreTests(unittest.TestCase):
    def test_targets(self):
        c = qcore.Circuit(1, 4)
        a = c.var("a", "uint[2]")
        f = c.var("f", "bool")
        c.x(0)
        c.store(a, 3)
        c.store(f, True)
        c.store(2, f)  # one clbit takes a bool
        c.store([0, 1], a)  # a register takes a uint's low bits, bit k into target[k]
        c.store([0, 1, 3], a)  # zero-extended into a wider register
        c.measure(0, 0)
        # a = 3, f = true; clbit 2 takes f, clbits 0 and 1 take a, and the last store
        # zero-extends a into clbit 3's place, leaving it 0.
        counts = qcore.run(c, 20, seed=3)
        self.assertEqual(counts, {"0111": 20})

    def test_bad_targets(self):
        c = qcore.Circuit(1, 2)
        a = c.var("a", "uint[2]")
        c.x(0)
        for target in (5, [0, 5], [0, 0], [], "a", 1.5, None):
            with self.subTest(target=target), self.assertRaises((ValueError, TypeError)):
                c.store(target, 1)
        with self.assertRaises(ValueError):
            c.store(0, 1)  # a clbit takes a bool, not a uint
        with self.assertRaises(ValueError):
            c.store([0, 1], expr.lift(1, "uint[3]"))
        other = qcore.Circuit(1, 1)
        with self.assertRaises(ValueError):
            other.store(a, 1)  # `a` is not declared here

    def test_a_store_into_a_clbit_has_no_readout_error(self):
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.store(0, True)
        noise = qcore.NoiseModel()
        noise.add_readout(1.0, 1.0)  # every measurement flips
        self.assertEqual(qcore.run(c, 50, seed=1, noise=noise), {"1": 50})


class ConditionTests(unittest.TestCase):
    def test_expression_conditions_steer_if_else_and_while(self):
        c, n = counter_circuit(3)
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(qcore.run(c, 30, seed=5, method=method), {"11": 30})

    def test_if_else_on_variables_and_clbits(self):
        c = qcore.Circuit(2, 2)
        f = c.var("f", "bool")
        c.h(0)
        c.measure(0, 0)
        then, other = c.body(), c.body()
        then.store(f, True)
        c.if_else(expr.clbit(0), then)
        flip = c.body()
        flip.x(1)
        c.if_else(f, flip, other)
        c.measure(1, 1)
        counts = qcore.run(c, 400, seed=2)
        self.assertEqual(set(counts), {"00", "11"})
        _, probabilities, dropped = qcore.outcome_average(c)
        self.assertAlmostEqual(probabilities["11"], 0.5, places=12)
        self.assertAlmostEqual(probabilities["00"], 0.5, places=12)

    def test_the_old_condition_forms_still_work(self):
        c = qcore.Circuit(1, 2)
        c.x(0)
        c.measure(0, 0)
        body = qcore.Circuit(1, 2)
        body.x(0)
        c.if_else((0, True), body)
        c.if_else(([0, 1], 1), body)
        c.measure(0, 1)
        self.assertEqual(qcore.run(c, 5, seed=0), {"11": 5})

    def test_conditions_must_be_bool_expressions(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[2]")
        for bad in (n, n + 1, 3, True):
            with self.subTest(repr(bad)), self.assertRaises(ValueError):
                c.if_else(bad, c.body())  # a uint, or not a condition at all
        c.if_else(expr.cast(n, "bool"), c.body())
        c.if_else(n == 1, c.body())

    def test_switch_reads_registers_variables_and_expressions(self):
        c = qcore.Circuit(3, 2)
        d = c.var("d", "uint[2]")
        c.x(0)
        c.measure(0, 0)  # c = 01
        c.store(d, expr.cast(expr.register([0, 1]), "uint[2]") + 1)  # d = 2
        marks = []
        for qubit in (0, 1, 2):
            body = c.body()
            body.x(qubit)
            marks.append(body)
        c.switch([0, 1], [([1], marks[0])])  # a register, as before
        c.switch(d, [([2], marks[1]), ([0, 1], marks[0])], marks[2])  # a variable
        c.switch(d + 1, [([3], marks[2])])  # an expression
        # qubit 0 was set by the first switch and not touched again; qubit 1 by the
        # second (d == 2); qubit 2 by the third (d + 1 == 3).
        c.measure(1, 1)
        counts = qcore.run(c, 10, seed=4)
        self.assertEqual(counts, {"11": 10})
        c2 = qcore.Circuit(1, 1)
        with self.assertRaises(ValueError):
            c2.switch("c", [([0], c2.body())])
        with self.assertRaises(ValueError):
            c2.switch(c2.var("flag", "bool") + 1, [([0], c2.body())])

    def test_loop_body_with_variables_takes_break_and_continue(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[4]")
        body = c.body(loop_body=True)
        self.assertTrue(body.is_loop_body)
        body.store(n, n + 1)
        stop = c.body(loop_body=True)
        stop.break_loop()
        body.if_else(n >= 5, stop)
        c.while_loop(expr.logic_not(False), body)
        c.store(0, n == 5)
        self.assertEqual(qcore.run(c, 3, seed=0), {"1": 3})


class BodyTests(unittest.TestCase):
    def test_a_body_shares_the_variables(self):
        c = qcore.Circuit(2, 1)
        n = c.var("n", "uint[3]", 2)
        body = c.body()
        self.assertEqual([(v.name, v.ty, v.init) for v in body.vars], [("n", "uint[3]", 2)])
        self.assertEqual((body.num_qubits, body.num_clbits), (2, 1))
        self.assertFalse(body.is_loop_body)
        self.assertEqual(len(body), 0)
        body.store(n, n + 1)
        c.if_else(expr.equal(n, 2), body)
        self.assertEqual(len(c), 1)

    def test_a_body_with_other_variables_is_refused(self):
        c = qcore.Circuit(1, 1)
        c.var("n", "uint[3]")
        other = qcore.Circuit(1, 1)
        other.var("m", "uint[3]")
        for build in (lambda: c.if_else((0, True), other), lambda: c.while_loop((0, True), other)):
            with self.assertRaises(ValueError) as cm:
                build()
            self.assertIn("Circuit.body()", str(cm.exception))
        # A body that declares none of them is fine when it uses none.
        plain = qcore.Circuit(1, 1)
        plain.x(0)
        c.if_else((0, True), plain)

    def test_variables_survive_bind_and_qasm_round_trips(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[3]", 4)
        theta = qcore.Param(0)
        c.rx(theta, 0)
        c.store(n, n + 1)
        self.assertEqual([v.init for v in c.bind([0.3]).vars], [4])
        again = qcore.from_qasm3(c.to_qasm3())
        self.assertEqual([(v.name, v.ty, v.init) for v in again.vars], [("n", "uint[3]", 4)])
        self.assertEqual(again.to_qasm3(), c.to_qasm3())


class RunTests(unittest.TestCase):
    def test_every_backend_runs_the_counter(self):
        c, _ = counter_circuit(3)
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(qcore.run(c, 7, seed=9, method=method), {"11": 7})
        self.assertEqual(qcore.run(c, 7, seed=9, method="auto"), {"11": 7})
        counts, memory = qcore.run(c, 4, seed=9, memory=True)
        self.assertEqual(memory.shape, (4, 2))  # the clbit register only, no variable

    def test_the_variables_reset_on_every_run_and_every_apply(self):
        c, _ = counter_circuit(3)
        session = qcore.Session(1, seed=1)
        # The qubit keeps its state between calls (three flips each), the counter does not:
        # a counter that survived would stop the second loop before it flipped anything.
        for flipped in (True, False, True):
            self.assertEqual(session.apply(c), [flipped, True])

    def test_a_zero_divisor_fails_the_run(self):
        c = qcore.Circuit(1, 1)
        n = c.var("n", "uint[3]", 4)
        c.x(0)
        c.store(n, n // (n - n))
        for method in METHODS:
            with self.subTest(method=method), self.assertRaises(ValueError) as cm:
                qcore.run(c, 3, seed=0, method=method)
            self.assertIn("zero", str(cm.exception).lower())
        with self.assertRaises(ValueError):
            qcore.outcome_average(c)

    def test_outcome_average_sees_the_decoder_decision(self):
        # A stored syndrome decides the correction: the exact distribution has the
        # corrected qubit always back at 0.
        c = qcore.Circuit(3, 2)
        d = c.var("d", "uint[2]")
        c.ry(0.9, 0)
        c.cx(0, 1)
        c.cx(0, 2)
        c.measure(1, 0)  # measure two copies of the state
        c.measure(2, 1)
        c.store(d, expr.cast(expr.register([0, 1]), "uint[2]"))
        mark = c.body()
        mark.x(0)
        c.switch(d, [([3], mark)])
        c.measure(0, 0)
        rho, probabilities, dropped = qcore.outcome_average(c)
        self.assertAlmostEqual(sum(probabilities.values()) + dropped, 1.0, places=12)
        self.assertEqual(dropped, 0.0)


class QiskitTests(unittest.TestCase):
    """Text Qiskit writes for circuits with variables is what `from_qasm3` reads."""

    def qiskit_counter(self):
        q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
        qc = QuantumCircuit(q, c)
        n = qc.add_var("n", qexpr.lift(0, types.Uint(3)))
        with qc.while_loop(qexpr.less(n, 3)):
            qc.x(0)
            qc.store(n, qexpr.add(n, 1))
        qc.measure(0, c[0])
        qc.store(c[1], qexpr.equal(n, 3))
        return qc

    def test_qiskit_text_runs_in_qcore(self):
        text = qasm3.dumps(self.qiskit_counter())
        circuit = qcore.from_qasm3(text)
        self.assertEqual([(v.name, v.ty, v.init) for v in circuit.vars], [("n", "uint[3]", 0)])
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(qcore.run(circuit, 9, seed=1, method=method), {"11": 9})

    def test_our_text_is_qiskits_text_for_the_same_circuit(self):
        qiskit_text = qasm3.dumps(self.qiskit_counter())
        c = qcore.Circuit(2, 2)
        n = c.var("n", "uint[3]")
        body = c.body()
        body.x(0)
        body.store(n, n + 1)
        c.while_loop(n < 3, body)
        c.measure(0, 0)
        c.store(1, expr.equal(n, 3))
        self.assertEqual(c.to_qasm3(), qiskit_text)

    def test_one_of_several_registers_read_whole_round_trips(self):
        q, a, b = QuantumRegister(2, "q"), ClassicalRegister(2, "a"), ClassicalRegister(1, "b")
        qc = QuantumCircuit(q, a, b)
        qc.x(0)
        qc.measure([0, 1], a)
        n = qc.add_var("n", qexpr.lift(0, types.Uint(2)))
        qc.store(n, a)
        qc.store(b[0], qexpr.equal(n, 1))
        circuit = qcore.from_qasm3(qasm3.dumps(qc))
        text = circuit.to_qasm3()
        self.assertIn("bit[2] c0;\nbit[1] c1;\n", text)
        self.assertIn("n = c0;\n", text)
        self.assertEqual(qcore.from_qasm3(text).to_qasm3(), text)
        self.assertEqual(qcore.run(qcore.from_qasm3(text), 5, seed=2), {"101": 5})


if __name__ == "__main__":
    unittest.main()
