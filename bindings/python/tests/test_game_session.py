"""The calls a game makes on a session (#536): `prepare`, `odds`, `correlation`, `wave`,
`link`, `fade`, `fork`, `save` and `Session.restore`, as `docs/game-session.md` describes
them for the Godot class."""

import math
import unittest

import numpy as np
import qcore

# `crates/qcore-rt/tests/session_save.rs`: one qubit in |0⟩, seed 0, before any draw.
GOLDEN = (
    "51434f524553455301000001afcd1d7b39a820e2f465b9a16a9e786e4f450980185dc406ec814c72a8b88bf8"
    "000000000000f03f000000000000000000000000000000000000000000000000ad170ca540c72721"
)

ENGINES = ("statevector", "density_matrix")


def sessions(num_qubits, seed=7):
    return [qcore.Session(num_qubits, seed=seed, method=m) for m in ENGINES]


def gates(num_qubits, *steps):
    circuit = qcore.Circuit(num_qubits)
    for name, *args in steps:
        getattr(circuit, name)(*args)
    return circuit


class OddsTests(unittest.TestCase):
    def test_odds_read_what_prepare_set(self):
        for s in sessions(4):
            s.prepare([3, 1], [5, 3, 2])
            np.testing.assert_allclose(s.odds([3, 1]), [0.5, 0.3, 0.2, 0.0], atol=1e-12)
            np.testing.assert_allclose(s.odds([1, 3]), [0.5, 0.2, 0.3, 0.0], atol=1e-12)
            self.assertEqual(s.odds([0]).shape, (2,))

    def test_odds_add_up_the_probabilities(self):
        s = qcore.Session(3, seed=1)
        s.apply(gates(3, ("h", 0), ("ry", 0.4, 2), ("cx", 0, 1)))
        full = s.probabilities()
        for qubits in ([0], [2, 0], [1, 2, 0]):
            expected = np.zeros(2 ** len(qubits))
            for basis, p in enumerate(full):
                outcome = sum(((basis >> q) & 1) << bit for bit, q in enumerate(qubits))
                expected[outcome] += p
            np.testing.assert_allclose(s.odds(qubits), expected, atol=1e-12)


class LinkTests(unittest.TestCase):
    def test_a_link_keeps_the_odds_and_part_of_the_wave(self):
        for agreement in (0.0, 0.15, 0.5, 0.85, 1.0):
            for s in sessions(2):
                s.prepare([1], [0.7, 0.3])
                s.link(1, 0, agreement)
                joint = s.odds([1, 0])
                self.assertAlmostEqual(joint[0] + joint[3], agreement, places=12)
                self.assertAlmostEqual(s.probability(1), 0.3, places=12)
                x, y = s.wave([1])
                kept = 2 * math.sqrt(agreement * (1 - agreement))
                self.assertAlmostEqual(x, 2 * math.sqrt(0.21) * kept, places=12)
                self.assertAlmostEqual(y, 0.0, places=12)
                link = s.correlation(1, 0)
                if agreement == 0.5:
                    self.assertAlmostEqual(link, 0.0, places=12)
                else:
                    self.assertGreater(link * (2 * agreement - 1), 0)

    def test_the_wave_tells_the_odds_after_the_ways_meet(self):
        s = qcore.Session(1, seed=3)
        s.apply(gates(1, ("ry", 1.1, 0), ("p", 0.6, 0)))
        x, y = s.wave([0])
        s.apply(gates(1, ("h", 0)))
        self.assertAlmostEqual((1 + x) / 2, 1 - s.probability(0), places=12)
        self.assertNotAlmostEqual(y, 0.0)


class EntanglementTests(unittest.TestCase):
    def test_a_bell_pair_is_fully_entangled_in_any_basis(self):
        for s in sessions(3):
            s.apply(gates(3, ("h", 0), ("cx", 0, 2), ("ry", 0.8, 0), ("rz", 1.4, 2)))
            self.assertAlmostEqual(s.entanglement(0, 2), 1.0, places=7)
            self.assertAlmostEqual(s.entanglement(0, 1), 0.0, places=7)
        s = qcore.Session(3, seed=1)
        s.apply(gates(3, ("h", 0), ("cx", 0, 2)))
        self.assertAlmostEqual(s.entanglement_with_rest(2), 1.0, places=12)
        self.assertAlmostEqual(s.entanglement_with_rest(1), 0.0, places=12)

    def test_three_qubits_share_a_ghz_link_but_no_pair_holds_it(self):
        s = qcore.Session(3, seed=1)
        s.apply(gates(3, ("h", 0), ("cx", 0, 1), ("cx", 1, 2)))
        for a, b in ((0, 1), (1, 2), (0, 2)):
            self.assertAlmostEqual(s.entanglement(a, b), 0.0, places=7)
            # Correlation alone would call every pair fully linked.
            self.assertAlmostEqual(s.correlation(a, b), 1.0, places=12)
        for q in range(3):
            self.assertAlmostEqual(s.entanglement_with_rest(q), 1.0, places=12)

    def test_noise_wears_it_down_like_a_werner_state(self):
        for amount in (0.0, 0.3, 0.5, 0.8):
            s = qcore.Session(2, seed=1, method="density_matrix")
            s.apply(gates(2, ("h", 0), ("cx", 0, 1)))
            s.fade(0, amount)
            p = 1 - amount
            self.assertAlmostEqual(s.entanglement(0, 1), max(0.0, (3 * p - 1) / 2), places=7)
        with self.assertRaisesRegex(ValueError, "pure session"):
            s.entanglement_with_rest(0)

    def test_refusals(self):
        s = qcore.Session(2, seed=1)
        for call in (
            lambda: s.entanglement(0, 0),
            lambda: s.entanglement(0, 2),
            lambda: s.entanglement_with_rest(2),
        ):
            with self.assertRaises(ValueError):
                call()


class RotateIfTests(unittest.TestCase):
    def test_the_target_turns_only_where_the_controls_are_1(self):
        for s in sessions(3):
            s.apply(gates(3, ("h", 0), ("h", 1)))
            s.rotate_if("RY", [0, 1], 2, math.pi)
            odds = s.odds([0, 1, 2])
            np.testing.assert_allclose(odds, [0.25, 0.25, 0.25, 0, 0, 0, 0, 0.25], atol=1e-12)

    def test_a_controlled_rotation_equals_the_textbook_circuit(self):
        t = 1.1
        crz = (("rz", t / 2, 1), ("cx", 0, 1), ("rz", -t / 2, 1), ("cx", 0, 1))
        cases = (
            ("RZ", crz),
            ("RY", (("ry", t / 2, 1), ("cx", 0, 1), ("ry", -t / 2, 1), ("cx", 0, 1))),
            ("RX", (("h", 1),) + crz + (("h", 1),)),
            ("P", (("cp", t, 0, 1),)),
        )
        for name, steps in cases:
            s, u = qcore.Session(2, seed=1), qcore.Session(2, seed=1)
            start = gates(2, ("ry", 0.9, 0), ("ry", 0.4, 1), ("rz", 0.3, 1))
            s.apply(start)
            u.apply(start)
            s.rotate_if(name, [0], 1, t)
            u.apply(gates(2, *steps))
            np.testing.assert_allclose(s.statevector(), u.statevector(), atol=1e-12, err_msg=name)

    def test_refusals_keep_the_state(self):
        s = qcore.Session(3, seed=2)
        s.apply(gates(3, ("h", 0), ("ry", 0.5, 1)))
        before = s.statevector()
        for args in (
            ("H", [0], 1, 0.5),
            ("RY", [], 1, 0.5),
            ("RY", [1], 1, 0.5),
            ("RY", [0, 0], 1, 0.5),
            ("RY", [3], 1, 0.5),
            ("RY", [0], 3, 0.5),
            ("RY", [0], 1, float("nan")),
        ):
            with self.assertRaises(ValueError):
                s.rotate_if(*args)
        np.testing.assert_array_equal(s.statevector(), before)


class RefusalTests(unittest.TestCase):
    def test_refusals_raise_and_keep_the_odds(self):
        for s in sessions(2):
            s.prepare([1], [1, 1])
            before = s.odds([0, 1])
            for call in (
                lambda: s.odds([]),
                lambda: s.wave([0, 0]),
                lambda: s.correlation(0, 0),
                lambda: s.odds([2]),
                lambda: s.link(0, 1, 0.5),  # qubit 1 is in use
                lambda: s.link(0, 1, 1.5),
                lambda: s.prepare([0, 1], [1, 1]),
                lambda: s.prepare([0], [1, 1, 1]),
                lambda: s.prepare([0], []),
                lambda: s.prepare([0], [-1, 2]),
                lambda: s.fade(2, 0.5),
            ):
                with self.assertRaises(ValueError):
                    call()
            np.testing.assert_allclose(s.odds([0, 1]), before, atol=1e-12)

    def test_a_qubit_in_use_is_named(self):
        s = qcore.Session(2)
        s.prepare([1], [1, 1])
        with self.assertRaisesRegex(ValueError, "reset it first"):
            s.link(0, 1, 0.5)

    def test_fade_needs_a_density_matrix(self):
        with self.assertRaises(ValueError):
            qcore.Session(1).fade(0, 0.5)
        with self.assertRaises(ValueError):
            qcore.Session(1, method="density_matrix").fade(0, 1.5)


class FadeTests(unittest.TestCase):
    def test_fade_moves_the_odds_to_half_and_weakens_links(self):
        s = qcore.Session(2, method="density_matrix")
        s.apply(gates(2, ("h", 0), ("cx", 0, 1)))
        s.fade(0, 0.4)
        self.assertAlmostEqual(s.probability(0), 0.5, places=12)
        self.assertAlmostEqual(s.correlation(0, 1), 0.6, places=12)
        s.fade(1, 1.0)
        self.assertAlmostEqual(s.correlation(0, 1), 0.0, places=12)


class ForkAndSaveTests(unittest.TestCase):
    def draws(self, s, count=24):
        flip = gates(3, ("h", 0), ("h", 1), ("h", 2))
        out = []
        for _ in range(count):
            s.apply(flip)
            out.extend(s.measure(q) for q in range(3))
        return out

    def test_a_fork_has_the_state_and_its_own_draws(self):
        for s in sessions(3):
            s.prepare([0, 1], [1, 2, 3, 4])
            copy = s.fork(99)
            np.testing.assert_allclose(copy.odds([0, 1]), s.odds([0, 1]), atol=0)
            again = s.fork(99)
            self.assertEqual(self.draws(copy), self.draws(again))
            self.assertNotEqual(self.draws(s.fork(1)), self.draws(s.fork(2)))
            copy.apply(gates(3, ("x", 2)))
            self.assertEqual(s.probability(2), 0.0)

    def test_a_restore_repeats_the_outcomes(self):
        for s in sessions(3):
            s.prepare([0, 1], [1, 2, 3, 4])
            self.draws(s, 3)
            data = s.save()
            self.assertIsInstance(data, bytes)
            loaded = qcore.Session.restore(data)
            self.assertEqual(loaded.num_qubits, 3)
            self.assertEqual(self.draws(s), self.draws(loaded))

    def test_the_save_format_is_the_one_every_binding_reads(self):
        self.assertEqual(qcore.Session(1, seed=0).save().hex(), GOLDEN)
        self.assertEqual(len(qcore.Session(3).save()), 52 + 16 * 2**3)
        self.assertEqual(len(qcore.Session(3, method="density_matrix").save()), 52 + 16 * 4**3)

    def test_sessions_that_cannot_be_saved_and_bad_bytes(self):
        for method in ("mps", "stabilizer"):
            with self.assertRaises(ValueError):
                qcore.Session(2, method=method).save()
        data = bytearray(qcore.Session(2).save())
        data[60] ^= 1
        for bad in (b"", b"not a save", bytes(data), bytes(data[:-1])):
            with self.assertRaises(ValueError):
                qcore.Session.restore(bad)


if __name__ == "__main__":
    unittest.main()
