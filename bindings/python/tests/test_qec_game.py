"""Smoke tests for the error-correction game in `bindings/python/examples/qec/`.

Fast (about a second): small distances, few shots, fixed seeds. The decoders are also
checked against hand-made fault sets without the simulator.
"""

import importlib.util
import io
import itertools
import random
import unittest
from contextlib import redirect_stderr
from pathlib import Path

GAME = Path(__file__).resolve().parents[1] / "examples" / "qec" / "qec_game.py"


def load_game():
    spec = importlib.util.spec_from_file_location("qec_game", GAME)
    if spec is None or spec.loader is None:
        raise ImportError(f"{GAME} not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g = load_game()


def quiet(_line):
    pass


def memory_bits(code, rounds, data_flips, meas_flips):
    """Clbits of `memory_circuit` for X faults `{round: {qubit}}` (round `rounds` = just
    before the final readout) and misread Z checks `{(round, check)}`, without the simulator."""
    current, bits = set(), []
    for r in range(rounds):
        current ^= data_flips.get(r, set())
        bits += [len(current & set(c)) % 2 ^ ((r, i) in meas_flips) for i, c in enumerate(code.z_checks)]
        bits += [0] * len(code.x_checks)
    current ^= data_flips.get(rounds, set())
    return bits + [int(q in current) for q in range(code.num_data)]


class CodeTest(unittest.TestCase):
    def test_layouts(self):
        for d in (3, 5, 7):
            with self.subTest(d=d):
                rep, surf = g.repetition_code(d), g.surface_code(d)
                g.check_code(rep)
                g.check_code(surf)
                self.assertEqual(rep.num_qubits, 2 * d - 1)
                self.assertEqual(len(surf.z_checks), (d * d - 1) // 2)
                self.assertEqual(len(surf.x_checks), (d * d - 1) // 2)
        with self.assertRaises(ValueError):
            g.surface_code(4)

    def test_lookup_corrects_every_single_error(self):
        code = g.surface_code(3)
        dec = g.LookupDecoder(code.z_checks, code.num_data)
        self.assertEqual(len(dec.table), 2 ** len(code.z_checks))
        for q in range(code.num_data):
            residual = dec.decode(dec.syndrome([q])) ^ {q}
            self.assertEqual(dec.syndrome(residual), (0,) * len(code.z_checks))
            self.assertEqual(len(residual & set(code.logical_z)) % 2, 0, q)

    def test_matching_corrects_every_fault_set_up_to_half_the_distance(self):
        rng = random.Random(1)
        for name, d in (("repetition", 5), ("surface", 3), ("surface", 5)):
            code = g.make_code(name, d)
            dec = g.MatchingDecoder(code.z_checks, code.num_data)
            faults = [("data", r, q) for r in range(d + 1) for q in range(code.num_data)]
            faults += [("meas", r, i) for r in range(d) for i in range(len(code.z_checks))]
            t = (d - 1) // 2
            sets = list(itertools.combinations(faults, t))
            for chosen in rng.sample(sets, min(len(sets), 1500)):
                data, meas = {}, set()
                for kind, r, x in chosen:
                    if kind == "data":
                        data.setdefault(r, set()).symmetric_difference_update({x})
                    else:
                        meas ^= {(r, x)}
                bits = memory_bits(code, d, data, meas)
                with self.subTest(code=name, d=d, faults=chosen):
                    self.assertFalse(g.decode_memory_shot(code, d, bits, dec))

    def test_pruned_exact_matching_is_optimal(self):
        code = g.surface_code(5)
        dec = g.MatchingDecoder(code.z_checks, code.num_data)

        def brute(events):
            if not events:
                return 0
            first, rest = events[0], events[1:]
            best = dec._boundary_cost(first) + brute(rest)
            for k, other in enumerate(rest):
                best = min(best, dec._pair_cost(first, other) + brute(rest[:k] + rest[k + 1 :]))
            return best

        rng = random.Random(2)
        for _ in range(150):
            events = sorted({(rng.randrange(5), rng.randrange(12)) for _ in range(rng.randrange(1, 9))})
            self.assertEqual(dec.match(events)[1], brute(events), events)


class GameTest(unittest.TestCase):
    def test_repetition_game_undoes_two_flips(self):
        rep = g.repetition_code(5)
        flips = [g.parse_flip("1@0", rep), g.parse_flip("3@1", rep)]
        result = g.play(rep, flips, rounds=3, seed=1, out=quiet)
        self.assertEqual(result.syndromes, [[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(result.correction_x, {1, 3})
        self.assertEqual((result.logical_before, result.logical_after), (1.0, 1.0))
        self.assertTrue(result.restored and result.won)

    def test_three_flips_at_once_beat_distance_five(self):
        rep = g.repetition_code(5)
        flips = [g.parse_flip(f, rep) for f in ("0@0", "1@0", "2@0")]
        result = g.play(rep, flips, rounds=3, seed=1, out=quiet)
        self.assertEqual(result.correction_x, {3, 4})
        self.assertFalse(result.won)
        self.assertEqual(result.readout, 1)

    def test_surface_game_x_and_z_errors(self):
        code = g.surface_code(3)
        flips = [g.parse_flip("X2@1", code), g.parse_flip("Z6@1", code)]
        result = g.play(code, flips, rounds=3, seed=2, out=quiet)
        # X1 differs from the X2 error by the boundary X check X1 X2: equivalent.
        self.assertEqual((result.correction_x, result.correction_z), ({1}, {6}))
        self.assertEqual((result.logical_before, result.logical_after), (-1.0, 1.0))
        self.assertTrue(result.restored and result.won)

    def test_lookup_decoder_game(self):
        code = g.surface_code(3)
        result = g.play(code, [g.parse_flip("X4@0", code)], rounds=1, seed=2, decoder="lookup", out=quiet)
        self.assertEqual(result.correction_x, {4})
        self.assertTrue(result.won)

    def test_noisy_game_is_reproducible(self):
        code = g.surface_code(5)
        runs = [g.play(code, [], rounds=3, logical=1, p=0.02, seed=5, out=quiet) for _ in range(2)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[0].readout, 1)

    def test_bad_flip_is_a_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            g.main(["surface", "--flip", "Q9@0"])
        self.assertEqual(caught.exception.code, 2)


class MonteCarloTest(unittest.TestCase):
    def test_reproducible_and_below_threshold_distance_helps(self):
        rep3, rep7 = g.repetition_code(3), g.repetition_code(7)
        first = g.logical_error_rate(rep3, 0.02, 1000, seed=11)
        self.assertEqual(first, g.logical_error_rate(rep3, 0.02, 1000, seed=11))
        large = g.logical_error_rate(rep7, 0.02, 1000, seed=11)
        # About 1.3 % against 0.05 % here; the gap is many standard errors wide.
        self.assertLess(large[0] + 5, first[0])

    def test_surface_memory_without_noise_never_fails(self):
        self.assertEqual(g.logical_error_rate(g.surface_code(3), 0.0, 50, seed=0), (0, 50))


if __name__ == "__main__":
    unittest.main()
