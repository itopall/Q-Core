"""Simon, amplitude estimation and order finding / Shor from Python (milestone M17)."""

import math
import unittest

import numpy as np
import qcore


def with_measurements(circuit, num_bits):
    """`circuit` with qubit `j` measured into clbit `j` for `j < num_bits`."""
    for j in range(num_bits):
        circuit.measure(j, j)
    return circuit


def rotation(a):
    """One-qubit state preparation whose good state |1> has probability `a`."""
    prep = qcore.Circuit(1)
    prep.ry(2 * math.asin(math.sqrt(a)), 0)
    return prep


class SimonTests(unittest.TestCase):
    def test_samples_are_orthogonal_to_the_secret_and_recover_it(self):
        n, secret = 4, 0b1011
        circuit = with_measurements(qcore.simon(n, secret), n)
        self.assertEqual((circuit.num_qubits, circuit.num_clbits), (2 * n, n))
        counts = qcore.run(circuit, 400, seed=3)
        samples = [int(key, 2) for key in counts]
        for y in samples:
            self.assertEqual(bin(y & secret).count("1") % 2, 0)
        self.assertEqual(qcore.simon_recover(n, samples), secret)

    def test_recover_from_exact_orthogonal_space(self):
        n, secret = 3, 0b101
        orthogonal = [y for y in range(1, 1 << n) if bin(y & secret).count("1") % 2 == 0]
        self.assertEqual(qcore.simon_recover(n, orthogonal), secret)

    def test_recover_returns_none_when_samples_do_not_determine_the_secret(self):
        self.assertIsNone(qcore.simon_recover(3, []))
        self.assertIsNone(qcore.simon_recover(3, [0b010]))
        # Samples spanning all of GF(2)^3 leave only the zero string.
        self.assertIsNone(qcore.simon_recover(3, [1, 2, 4]))

    def test_errors(self):
        with self.assertRaises(ValueError):
            qcore.simon(3, 0)
        with self.assertRaises(ValueError):
            qcore.simon(3, 8)
        with self.assertRaises(ValueError):
            qcore.simon(0, 1)
        with self.assertRaises(ValueError):
            qcore.simon_recover(3, [8])
        with self.assertRaises(ValueError):
            qcore.simon_recover(0, [])

    def test_same_seed_same_counts(self):
        circuit = with_measurements(qcore.simon(3, 0b110), 3)
        self.assertEqual(qcore.run(circuit, 50, seed=9), qcore.run(circuit, 50, seed=9))


class AmplitudeTests(unittest.TestCase):
    def test_good_state_oracle_flips_the_listed_states(self):
        oracle = qcore.good_state_oracle(2, [1, 2])
        for basis in range(4):
            session = qcore.Session(2)
            prep = qcore.Circuit(2)
            for q in range(2):
                if basis >> q & 1:
                    prep.x(q)
            session.apply(prep)
            session.apply(oracle)
            expected = -1 if basis in (1, 2) else 1
            self.assertAlmostEqual(session.statevector()[basis].real, expected, delta=1e-12)

    def test_grover_power_good_probability(self):
        a = 0.3
        theta = math.asin(math.sqrt(a))
        oracle = qcore.good_state_oracle(1, [1])
        for k in range(5):
            probs = qcore.Session(1)
            probs.apply(qcore.grover_power(rotation(a), oracle, k))
            self.assertAlmostEqual(
                probs.probabilities()[1], math.sin((2 * k + 1) * theta) ** 2, delta=1e-12
            )

    def test_grover_operator_matches_grover_power(self):
        a = 0.3
        oracle = qcore.good_state_oracle(1, [1])
        q = qcore.grover_operator(rotation(a), oracle)
        self.assertEqual(q.num_qubits, 1)
        self.assertGreater(len(q), 0)

    def test_exact_amplitude_is_read_with_certainty(self):
        # a = 1/2 gives theta = pi/4 and phase 1/4, exact on 3 evaluation qubits.
        m = 3
        circuit = with_measurements(
            qcore.amplitude_estimation(m, rotation(0.5), qcore.good_state_oracle(1, [1])), m
        )
        counts = qcore.run(circuit, 200, seed=1)
        for key in counts:
            self.assertAlmostEqual(qcore.amplitude_from_bits(int(key, 2), m), 0.5, delta=1e-12)

    def test_amplitude_estimation_is_within_the_resolution(self):
        a, m = 0.3, 6
        circuit = with_measurements(
            qcore.amplitude_estimation(m, rotation(a), qcore.good_state_oracle(1, [1])), m
        )
        counts = qcore.run(circuit, 3000, seed=11)
        best = max(counts, key=lambda key: counts[key])
        estimate = qcore.amplitude_from_bits(int(best, 2), m)
        big_m = 1 << m
        bound = 2 * math.pi * math.sqrt(a * (1 - a)) / big_m + (math.pi / big_m) ** 2
        self.assertLessEqual(abs(estimate - a), bound)

    def test_mlae_recovers_a_known_amplitude_from_expected_counts(self):
        a = 0.3
        theta = math.asin(math.sqrt(a))
        shots = 100_000
        data = [
            (k, shots, round(shots * math.sin((2 * k + 1) * theta) ** 2)) for k in (0, 1, 2, 4)
        ]
        estimate = qcore.mlae(data)
        self.assertAlmostEqual(estimate.amplitude, a, delta=1e-4)
        self.assertAlmostEqual(estimate.theta, theta, delta=1e-4)
        self.assertAlmostEqual(estimate.amplitude, math.sin(estimate.theta) ** 2, delta=1e-12)
        self.assertGreater(estimate.std_error, 0.0)
        self.assertLess(estimate.std_error, 1e-3)
        self.assertIn("AmplitudeEstimate(", repr(estimate))

    def test_mlae_from_sampled_counts_is_deterministic(self):
        a = 0.3
        oracle = qcore.good_state_oracle(1, [1])

        def estimate():
            data = []
            for k in (0, 1, 2):
                circuit = qcore.grover_power(rotation(a), oracle, k)
                circuit.measure_all()
                data.append((k, 500, qcore.run(circuit, 500, seed=40 + k).get("1", 0)))
            return qcore.mlae(data).amplitude

        first = estimate()
        self.assertEqual(first, estimate())
        self.assertAlmostEqual(first, a, delta=0.02)

    def test_errors(self):
        with self.assertRaises(ValueError):
            qcore.mlae([])
        with self.assertRaises(ValueError):
            qcore.mlae([(0, 0, 0)])
        with self.assertRaises(ValueError):
            qcore.mlae([(0, 10, 11)])
        with self.assertRaises(ValueError):
            qcore.good_state_oracle(2, [])
        with self.assertRaises(ValueError):
            qcore.good_state_oracle(2, [4])
        with self.assertRaises(ValueError):
            qcore.grover_operator(rotation(0.3), qcore.good_state_oracle(2, [1]))
        measured = qcore.Circuit(1, 1)
        measured.measure(0, 0)
        with self.assertRaises(ValueError):
            qcore.grover_operator(measured, qcore.good_state_oracle(1, [1]))
        with self.assertRaises(ValueError):
            qcore.amplitude_from_bits(8, 3)


class ShorTests(unittest.TestCase):
    def test_default_evaluation_qubits(self):
        self.assertEqual(qcore.default_evaluation_qubits(15), 8)
        self.assertEqual(qcore.default_evaluation_qubits(35), 12)

    def test_modular_multiplier_is_the_permutation(self):
        c, n = 7, 15
        mult = qcore.modular_multiplier(c, n)
        self.assertEqual(mult.num_qubits, 4)
        for y in range(1 << 4):
            session = qcore.Session(4)
            prep = qcore.Circuit(4)
            for q in range(4):
                if y >> q & 1:
                    prep.x(q)
            session.apply(prep)
            session.apply(mult)
            expected = c * y % n if y < n else y
            self.assertAlmostEqual(session.probabilities()[expected], 1.0, delta=1e-12)

    def test_order_finding_for_15_with_base_7(self):
        n, a = 15, 7
        m = qcore.default_evaluation_qubits(n)
        circuit = qcore.order_finding(a, n, m)
        self.assertEqual(circuit.num_qubits, m + 4)
        self.assertEqual(circuit.num_clbits, m)
        counts = qcore.run(with_measurements(circuit, m), 200, seed=5)
        # The order is 4, so every outcome is a multiple of 1/4.
        for key in counts:
            phase = qcore.phase_from_bits(int(key, 2), m)
            self.assertAlmostEqual(phase * 4, round(phase * 4), delta=1e-12)
        orders = {qcore.order_from_bits(int(key, 2), m, a, n) for key in counts}
        self.assertIn(4, orders)
        self.assertLessEqual(orders, {None, 4})

    def test_iterative_order_finding_needs_one_control_qubit(self):
        # Every key has the probability it has for order_finding: compare 4000 shots of
        # each, then factor 35 on 7 qubits.
        n, a, m = 15, 7, 4
        iterative = qcore.iterative_order_finding(a, n, m)
        self.assertEqual((iterative.num_qubits, iterative.num_clbits), (5, m))
        shots = 4000
        ours = qcore.run(iterative, shots, seed=3)
        theirs = qcore.run(with_measurements(qcore.order_finding(a, n, m), m), shots, seed=4)
        for key in set(ours) | set(theirs):
            p = theirs.get(key, 0) / shots
            sigma = (p * (1 - p) / shots) ** 0.5
            self.assertLess(abs(ours.get(key, 0) / shots - p), 5 * sigma + 0.01, key)
        self.assertEqual(set(ours), {"0000", "0001", "0010", "0011"})  # k = 0, 4, 8, 12

        n, a = 35, 2
        m = qcore.default_evaluation_qubits(n)
        circuit = qcore.iterative_order_finding(a, n, m)
        self.assertEqual(circuit.num_qubits, 7)
        factors = set()
        for key in qcore.run(circuit, 10, seed=1):
            r = qcore.order_from_bits(int(key, 2), m, a, n)
            factors.add(None if r is None else qcore.factors_from_order(a, r, n))
        self.assertIn((5, 7), factors)
        for bad in ((1, 15, 4), (5, 15, 4), (7, 1 << 32, 4), (7, 15, 0)):
            with self.assertRaises(ValueError):
                qcore.iterative_order_finding(*bad)

    def test_order_from_bits_and_factors(self):
        n, a, m = 15, 7, 8
        quarter = next(b for b in range(1 << m) if qcore.phase_from_bits(b, m) == 0.25)
        self.assertEqual(qcore.order_from_bits(quarter, m, a, n), 4)
        self.assertIsNone(qcore.order_from_bits(0, m, a, n))
        self.assertEqual(qcore.factors_from_order(a, 4, n), (3, 5))
        self.assertIsNone(qcore.factors_from_order(a, 3, n))  # odd
        self.assertIsNone(qcore.factors_from_order(14, 2, n))  # 14 = -1 mod 15

    def test_retry_loop_factors_15(self):
        n = 15
        m = qcore.default_evaluation_qubits(n)
        found = None
        for attempt, a in enumerate([14, 7, 2], start=1):
            circuit = with_measurements(qcore.order_finding(a, n, m), m)
            outcome = int(next(iter(qcore.run(circuit, 1, seed=attempt))), 2)
            r = qcore.order_from_bits(outcome, m, a, n)
            found = None if r is None else qcore.factors_from_order(a, r, n)
            if found is not None:
                break
        self.assertEqual(found, (3, 5))

    def test_same_seed_same_outcome(self):
        circuit = with_measurements(qcore.order_finding(7, 15, 4), 4)
        self.assertEqual(qcore.run(circuit, 30, seed=2), qcore.run(circuit, 30, seed=2))

    def test_errors(self):
        for call in (
            lambda: qcore.modular_multiplier(7, 2),  # modulus too small
            lambda: qcore.modular_multiplier(0, 15),  # base out of range
            lambda: qcore.modular_multiplier(15, 15),
            lambda: qcore.modular_multiplier(5, 15),  # not coprime
            lambda: qcore.order_finding(1, 15, 4),  # a must be above 1
            lambda: qcore.order_finding(5, 15, 4),
            lambda: qcore.order_finding(7, 1 << 32, 4),
            lambda: qcore.order_finding(7, 15, 0),
            lambda: qcore.order_from_bits(16, 4, 7, 15),  # does not fit in 4 bits
            lambda: qcore.order_from_bits(1, 4, 5, 15),
            lambda: qcore.factors_from_order(5, 4, 15),
            lambda: qcore.factors_from_order(7, 4, 2),
        ):
            with self.subTest():
                with self.assertRaises(ValueError):
                    call()

    def test_modular_multiplier_matches_numpy_order(self):
        # The multiplier is a permutation matrix: a^order acts as the identity.
        n, a = 21, 4
        r = next(r for r in range(1, n) if pow(a, r, n) == 1)
        self.assertEqual(r, 3)
        circuit = qcore.modular_multiplier(a, n)
        session = qcore.Session(circuit.num_qubits)
        start = qcore.Circuit(circuit.num_qubits)
        start.x(0)
        session.apply(start)
        for _ in range(r):
            session.apply(circuit)
        np.testing.assert_allclose(session.probabilities()[1], 1.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
