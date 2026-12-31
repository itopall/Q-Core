"""`qcore.pauli_propagation`: values, the reported bound, options and errors."""

import math
import unittest

import qcore


class PauliPropagationTests(unittest.TestCase):
    @staticmethod
    def circuit(n):
        c = qcore.Circuit(n)
        for layer in range(3):
            for q in range(n):
                c.ry(0.3 + 0.1 * q + layer, q)
                c.rz(0.7 - 0.2 * q, q)
            for q in range(n - 1):
                c.cx(q, q + 1)
            c.cp(0.9, 0, n - 1)
        return c

    def test_small_circuits_equal_the_state_vector(self):
        c = self.circuit(6)
        terms = [("ZIIIII", 0.5), ("XX", [1, 4], -1.5), ("IIYIIZ", 2.0), ("", [], 0.25)]
        p = qcore.pauli_propagation(c, terms, min_coeff=0)
        self.assertAlmostEqual(p["value"], qcore.expectation(c, terms), delta=1e-12)
        self.assertEqual((p["error_bound"], p["dropped_terms"]), (0.0, 0))
        self.assertEqual(p["observable_norm"], 4.25)
        self.assertIs(p["bound_is_informative"], True)
        self.assertGreater(p["rotations"], 0)

    def test_the_bound_covers_the_error(self):
        c = self.circuit(6)
        terms = [("IIZIII", 1.0)]
        exact = qcore.expectation(c, terms)
        for options in ({"min_coeff": 0.05}, {"min_coeff": 0, "max_terms": 40}):
            p = qcore.pauli_propagation(c, terms, **options)
            self.assertGreater(p["dropped_terms"], 0)
            self.assertLessEqual(abs(p["value"] - exact), p["error_bound"])
            self.assertLessEqual(p["peak_terms"], options.get("max_terms", 4**6))
        hopeless = qcore.pauli_propagation(c, terms, min_coeff=2.0)
        self.assertIs(hopeless["bound_is_informative"], False)

    def test_more_than_a_thousand_qubits(self):
        n = 1200
        c = qcore.Circuit(n)
        c.rx(0.4, 0)
        for q in range(n - 1):
            c.cx(q, q + 1)
        p = qcore.pauli_propagation(c, [("Z", [n - 1], 1.0)])
        self.assertAlmostEqual(p["value"], math.cos(0.4), delta=1e-15)
        dense = qcore.pauli_propagation(c, [("Z" + "I" * (n - 1), 1.0)])
        self.assertEqual(dense, p)

    def test_errors(self):
        c = self.circuit(3)
        z = [("ZII", 1.0)]
        for options in ({"min_coeff": -1.0}, {"min_coeff": math.nan}, {"max_terms": 0}):
            with self.assertRaisesRegex(ValueError, "cut-off"):
                qcore.pauli_propagation(c, z, **options)
        with self.assertRaisesRegex(ValueError, "observable acts on 2 qubits"):
            qcore.pauli_propagation(c, [("ZI", 1.0)])
        with self.assertRaisesRegex(ValueError, "negative"):
            qcore.pauli_propagation(c, [("Z", [-1], 1.0)])
        measured = qcore.Circuit(1, 1)
        measured.measure(0, 0)
        with self.assertRaisesRegex(ValueError, "measure"):
            qcore.pauli_propagation(measured, [("Z", 1.0)])
        parametric = qcore.Circuit(1)
        parametric.rx(qcore.Param(0), 0)
        with self.assertRaisesRegex(ValueError, "unbound"):
            qcore.pauli_propagation(parametric, [("Z", 1.0)])


if __name__ == "__main__":
    unittest.main()
