"""Tests for the qcore Python module, cross-checked against Qiskit Aer.

Run from the repository root after `maturin develop` (see README.md):
    .venv-fixtures/bin/python -I -m unittest discover -s bindings/python/tests -v
"""

import ast
import importlib.util
import inspect
import math
import unittest
from pathlib import Path

import numpy as np
import qcore
from qiskit import qasm3, transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

RING4 = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
TOLERANCE = 1e-10
STUB = Path(__file__).resolve().parents[1] / "python" / "qcore" / "__init__.pyi"
SYNC_STUB_DOCS = Path(__file__).resolve().parents[3] / "tools" / "sync_stub_docs.py"


def zz_label(n, i, j):
    return "".join("Z" if q in (i, j) else "I" for q in reversed(range(n)))


def aer_qaoa_state(n, edges, reps, params):
    """Qiskit's own qaoa_ansatz, bound by parameter name, simulated with Aer."""
    cost = SparsePauliOp([zz_label(n, i, j) for i, j, _ in edges], [-w / 2 for _, _, w in edges])
    ansatz = qaoa_ansatz(cost, reps=reps)
    values = {}
    for p in ansatz.parameters:
        layer = int(p.name.split("[")[1].rstrip("]"))
        values[p] = params[layer] if p.name.startswith("γ") else params[reps + layer]
    qc = ansatz.assign_parameters(values)
    qc.save_statevector()
    sim = AerSimulator(method="statevector")
    return np.asarray(sim.run(transpile(qc, sim, optimization_level=0)).result().get_statevector())


def distance_up_to_global_phase(ours, theirs):
    i = int(np.argmax(np.abs(theirs)))
    phase = ours[i] / theirs[i]
    phase /= abs(phase)
    return float(np.max(np.abs(ours - phase * theirs)))


class BasicTests(unittest.TestCase):
    def test_bell_state_and_counts(self):
        c = qcore.Circuit(2)
        c.h(0)
        c.cx(0, 1)
        sv = qcore.statevector(c)
        np.testing.assert_allclose(sv, [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], atol=1e-12)

        m = qcore.Circuit(2, 2)
        m.h(0)
        m.cx(0, 1)
        m.measure_all()
        counts = qcore.run(m, 2000, seed=7)
        self.assertEqual(set(counts), {"00", "11"})
        self.assertEqual(sum(counts.values()), 2000)
        self.assertEqual(counts, qcore.run(m, 2000, seed=7))

    def test_blocking_and_remap_switches_do_not_change_results(self):
        qc = transpile(random_circuit(8, 12, max_operands=2, seed=11),
                       basis_gates=["h", "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"],
                       optimization_level=0)
        c = qcore.from_qasm3(qasm3.dumps(qc))
        want = qcore.statevector(c, block_qubits=0)
        for block_qubits in (2, 3, 5):
            for remap in (False, True):
                np.testing.assert_array_equal(qcore.statevector(c, block_qubits=block_qubits, remap=remap),
                                              want, f"block_qubits={block_qubits}, remap={remap}")

    def test_session_game_loop(self):
        """A two-qubit "guess the entangled coin" loop: entangle, peek, measure, reset."""
        def play(seed):
            s = qcore.Session(2, seed=seed)
            entangle = qcore.Circuit(2)
            entangle.h(0)
            entangle.cx(0, 1)
            rounds = []
            for _ in range(200):
                s.apply(entangle)
                self.assertAlmostEqual(s.probability(1), 0.5, places=12)
                np.testing.assert_allclose(s.probabilities(), [0.5, 0, 0, 0.5], atol=1e-12)
                a = s.measure(0)
                self.assertEqual(s.measure(1), a)  # the partner always agrees
                rounds.append(a)
                s.reset(0)
                s.reset(1)
            return rounds

        rounds = play(3)
        self.assertTrue(40 < sum(rounds) < 160)
        self.assertEqual(rounds, play(3))
        self.assertNotEqual(rounds, play(4))

    def test_noisy_session_game_loop(self):
        """The entangled-coin loop on noisy qubits: partners disagree at the rate the
        batch run predicts, readout flips only reported bits, and a seed repeats."""
        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.1)
        noise.add_depolarizing(0.1, num_qubits=2)
        noise.add_readout(0.05, 0.05)
        entangle = qcore.Circuit(2)
        entangle.h(0)
        entangle.cx(0, 1)
        rounds = 4000

        def play(seed):
            s = qcore.Session(2, seed=seed, noise=noise)
            out = []
            for _ in range(rounds):
                s.apply(entangle)
                out.append((s.measure(0), s.measure(1)))
                s.reset(0)
                s.reset(1)
            return out

        out = play(3)
        self.assertEqual(out, play(3))
        self.assertNotEqual(out, play(4))
        disagree = sum(a != b for a, b in out) / rounds
        measured = qcore.Circuit(2, 2)
        measured.h(0)
        measured.cx(0, 1)
        measured.measure_all()
        counts = qcore.run(measured, rounds, seed=5, noise=noise)
        want = (counts.get("01", 0) + counts.get("10", 0)) / rounds
        p = (disagree + want) / 2
        self.assertLess(abs(disagree - want), 5 * (2 * p * (1 - p) / rounds) ** 0.5)
        self.assertGreater(want, 0.1)  # noiseless partners never disagree

        flips = qcore.NoiseModel()
        flips.add_readout(1.0, 1.0)
        s = qcore.Session(1, noise=flips)
        self.assertTrue(s.measure(0))  # a true 0 always reads as 1
        np.testing.assert_array_equal(s.probabilities(), [1.0, 0.0])

    def test_session_apply_with_measurements_and_errors(self):
        s = qcore.Session(2)
        flip = qcore.Circuit(2)
        flip.x(1)
        read = qcore.Circuit(2, 2)
        read.measure_all()
        s.apply(flip)
        self.assertEqual(s.apply(read), [False, True])
        np.testing.assert_allclose(s.statevector(), [0, 0, 1, 0], atol=1e-12)
        self.assertEqual(len(s.sample(10)), 10)
        self.assertAlmostEqual(s.expectation([("ZI", 1.0)]), -1.0, places=12)
        with self.assertRaises(ValueError):
            s.apply(qcore.Circuit(3))
        with self.assertRaises(ValueError):
            s.measure(2)
        self.assertEqual(s.num_qubits, 2)

    def test_noisy_run_matches_aer(self):
        """The same depolarizing + readout model in Qiskit Aer and in Q-Core."""
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

        qc = transpile(random_circuit(3, 4, max_operands=2, seed=21),
                       basis_gates=["h", "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"],
                       optimization_level=0)
        qc.measure_all()
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.04, 1), ["h", "rx", "ry", "rz", "p"])
        aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.08, 2), ["cx", "cz", "swap", "cp"])
        aer_noise.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.05, 0.95]]))
        shots = 20_000
        aer = AerSimulator(noise_model=aer_noise).run(qc, shots=shots, seed_simulator=3).result().get_counts()

        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.04)
        noise.add_depolarizing(0.08, num_qubits=2)
        noise.add_readout(0.03, 0.05)
        ours = qcore.run(qcore.from_qasm3(qasm3.dumps(qc)), shots, seed=3, noise=noise)
        # Both are samples: compare frequencies within 6 sigma of their difference.
        for key in set(aer) | set(ours):
            a, b = aer.get(key, 0) / shots, ours.get(key, 0) / shots
            p = (a + b) / 2
            self.assertLessEqual(abs(a - b), 6 * math.sqrt(2 * p * (1 - p) / shots) + 1e-9, key)

    def test_thermal_relaxation_run_matches_aer(self):
        from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

        qc = transpile(random_circuit(3, 4, max_operands=2, seed=8),
                       basis_gates=["h", "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"],
                       optimization_level=0)
        qc.measure_all()
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(thermal_relaxation_error(40.0, 25.0, 6.0),
                                              ["h", "rx", "ry", "rz", "p"])
        shots = 20_000
        aer = AerSimulator(noise_model=aer_noise).run(qc, shots=shots, seed_simulator=5).result().get_counts()
        noise = qcore.NoiseModel()
        noise.add_thermal_relaxation(40.0, 25.0, 6.0)
        ours = qcore.run(qcore.from_qasm3(qasm3.dumps(qc)), shots, seed=5, noise=noise)
        for key in set(aer) | set(ours):
            a, b = aer.get(key, 0) / shots, ours.get(key, 0) / shots
            p = (a + b) / 2
            self.assertLessEqual(abs(a - b), 6 * math.sqrt(2 * p * (1 - p) / shots) + 1e-9, key)

    def test_delay_relaxation_matches_aer(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Delay
        from qiskit_aer.noise import NoiseModel, pauli_error
        from qiskit_aer.noise.passes import RelaxationNoisePass

        qc = QuantumCircuit(2)
        qc.x(0)
        qc.h(1)
        qc.delay(1.5, 0, unit="us")
        qc.delay(300, 1)  # dt
        qc.cx(1, 0)
        qc.delay(800, 1, unit="ns")
        qc.h(1)
        qc.measure_all()
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(pauli_error([("X", 0.1), ("I", 0.9)]), "delay")
        aer_noise._custom_noise_passes.append(RelaxationNoisePass(
            [2e-6, 3e-6], [1.5e-6, 1e-6], dt=2e-9, op_types=[Delay],
            excited_state_populations=[0.0, 0.1]))
        shots = 20_000
        aer = AerSimulator(noise_model=aer_noise).run(qc, shots=shots, seed_simulator=4).result().get_counts()
        noise = qcore.NoiseModel()
        noise.add_pauli([("X", 0.1)], gates=["delay"])
        noise.add_delay_relaxation(2e-6, 1.5e-6)
        noise.add_delay_relaxation(3e-6, 1e-6, excited_state_population=0.1, qubits=[1])
        noise.set_dt(2e-9)
        circuit = qcore.from_qasm3(qasm3.dumps(qc))
        for method in ("statevector", "mps", "density_matrix"):
            ours = qcore.run(circuit, shots, seed=4, noise=noise, method=method)
            for key in set(aer) | set(ours):
                a, b = aer.get(key, 0) / shots, ours.get(key, 0) / shots
                p = (a + b) / 2
                self.assertLessEqual(abs(a - b), 6 * math.sqrt(2 * p * (1 - p) / shots) + 1e-9,
                                     (method, key))

    def test_id_is_the_idle_noise_hook(self):
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.id(0)
        c.x(0)
        c.measure(0, 0)
        self.assertIn("id q[0];", c.to_qasm3())
        self.assertEqual(len(qcore.from_qasm3(c.to_qasm3())), 4)
        with self.assertRaises(ValueError):
            c.id(1)
        flip = qcore.NoiseModel()
        flip.add_pauli([("X", 1.0)], gates=["id"])
        other = qcore.NoiseModel()
        other.add_pauli([("X", 1.0)], gates=["x"])
        for method in ("statevector", "stabilizer", "mps", "density_matrix"):
            self.assertEqual(qcore.run(c, 20, seed=1, method=method), {"0": 20}, method)
            self.assertEqual(qcore.run(c, 20, seed=1, method=method, noise=flip), {"1": 20}, method)
            # An error on `x` composes on the two x gates only: X·X cancels, id stays clean.
            self.assertEqual(qcore.run(c, 20, seed=1, method=method, noise=other), {"0": 20}, method)

    def test_id_noise_matches_aer(self):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, pauli_error

        qc = QuantumCircuit(2)
        qc.h(0)
        qc.id(0)
        qc.cx(0, 1)
        qc.id(1)
        qc.h(1)
        qc.measure_all()
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(pauli_error([("X", 0.2), ("I", 0.8)]), "id")
        shots = 20_000
        aer = AerSimulator(noise_model=aer_noise).run(qc, shots=shots, seed_simulator=4).result().get_counts()
        noise = qcore.NoiseModel()
        noise.add_pauli([("X", 0.2)], gates=["id"])
        circuit = qcore.from_qasm3(qasm3.dumps(qc))
        for method in ("statevector", "mps", "density_matrix"):
            ours = qcore.run(circuit, shots, seed=4, noise=noise, method=method)
            for key in set(aer) | set(ours):
                a, b = aer.get(key, 0) / shots, ours.get(key, 0) / shots
                p = (a + b) / 2
                self.assertLessEqual(abs(a - b), 6 * math.sqrt(2 * p * (1 - p) / shots) + 1e-9,
                                     (method, key))

    def test_delay_is_the_identity_and_checks_its_arguments(self):
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.delay(100, 0)
        c.delay(2.5, 0, unit="us")
        c.measure(0, 0)
        self.assertEqual(len(c), 4)
        self.assertIn("delay[100dt] q[0];", c.to_qasm3())
        self.assertIn("delay[2.5us] q[0];", c.to_qasm3())
        for method in ("statevector", "stabilizer", "mps", "density_matrix"):
            self.assertEqual(qcore.run(c, 10, method=method), {"1": 10}, method)
        with self.assertRaises(ValueError):
            c.delay(1.5, 0)  # dt takes an integer
        with self.assertRaises(ValueError):
            c.delay(-1.0, 0, unit="ns")
        with self.assertRaises(ValueError):
            c.delay(1.0, 0, unit="ps")
        noise = qcore.NoiseModel()
        with self.assertRaises(ValueError):
            noise.set_dt(0.0)
        with self.assertRaises(ValueError):
            noise.add_delay_relaxation(1e-6, 3e-6)
        noise.add_delay_relaxation(1e-6, 1e-6)
        with self.assertRaises(ValueError):
            qcore.run(c, 10, noise=noise)  # a dt delay without set_dt

    def test_stabilizer_method(self):
        n = 200
        ghz = qcore.Circuit(n, n)
        ghz.h(0)
        for q in range(1, n):
            ghz.cx(q - 1, q)
        ghz.measure_all()
        counts = qcore.run(ghz, 100, seed=2, method="stabilizer")
        self.assertEqual(set(counts), {"0" * n, "1" * n})
        bell = qcore.Circuit(2, 2)
        bell.h(0)
        bell.cx(0, 1)
        bell.measure_all()
        noise = qcore.NoiseModel()
        # After cx, so X or Y on one qubit breaks the correlation (an error after h
        # acting on |+> would not show in the outcomes).
        noise.add_depolarizing(0.1, num_qubits=2)
        noisy = qcore.run(bell, 2000, seed=1, noise=noise, method="stabilizer")
        self.assertGreater(noisy.get("01", 0) + noisy.get("10", 0), 0)
        t = qcore.Circuit(1, 1)
        t.t(0)
        with self.assertRaises(ValueError):
            qcore.run(t, 10, method="stabilizer")
        with self.assertRaises(ValueError):
            qcore.run(bell, 10, method="unitary")  # not a method name
        damping = qcore.NoiseModel()
        damping.add_amplitude_damping(0.1)
        with self.assertRaises(ValueError):
            qcore.run(bell, 10, noise=damping, method="stabilizer")

    def test_noise_model_errors(self):
        noise = qcore.NoiseModel()
        with self.assertRaises(ValueError):
            noise.add_depolarizing(1.5)
        with self.assertRaises(ValueError):
            noise.add_pauli([("Q", 0.1)])
        with self.assertRaises(ValueError):
            noise.add_readout(-0.1, 0.0)
        with self.assertRaises(ValueError):
            noise.add_thermal_relaxation(10.0, 25.0, 1.0)  # T2 > 2*T1
        with self.assertRaises(ValueError):
            noise.add_amplitude_damping(1.5)
        noise.add_pauli([("XZ", 0.1)])
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.measure(0, 0)
        self.assertEqual(qcore.run(c, 50, noise=noise), {"1": 50})

    def test_noise_rules_by_gate_and_qubits(self):
        c = qcore.Circuit(2, 2)
        c.x(0)
        c.x(1)
        c.measure_all()
        noise = qcore.NoiseModel()
        noise.add_pauli([("X", 1.0)])                          # every gate: flips back
        self.assertEqual(qcore.run(c, 20, noise=noise), {"00": 20})
        noise.add_pauli([("X", 1.0)], gates=["x"])             # composes: X·X, no error
        self.assertEqual(qcore.run(c, 20, noise=noise), {"11": 20})
        noise.add_pauli([("X", 1.0)], gates=["x"], qubits=[1])  # replaces both on qubit 1
        self.assertEqual(qcore.run(c, 20, noise=noise), {"01": 20})
        for method in ("stabilizer", "mps", "density_matrix"):
            self.assertEqual(qcore.run(c, 20, noise=noise, method=method), {"01": 20}, method)
        with self.assertRaises(ValueError):
            noise.add_pauli([("X", 0.1)], gates=["ccx"])
        with self.assertRaises(ValueError):
            noise.add_pauli([("X", 0.1)], gates=["cx"])
        with self.assertRaises(ValueError):
            noise.add_depolarizing(0.1, num_qubits=2, qubits=[0, 0])
        with self.assertRaises(ValueError):
            noise.add_kraus([np.eye(3)])
        with self.assertRaises(ValueError):
            noise.add_kraus([np.ones((4, 4))])

    def test_add_calls_compose_and_name_measure_reset_and_mcphase(self):
        # Two calls without `gates` compose (Aer's add_all_qubit_quantum_error); before
        # M9 the second replaced the first.
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.measure(0, 0)
        twice = qcore.NoiseModel()
        twice.add_pauli([("X", 1.0)])
        twice.add_pauli([("X", 1.0)])
        self.assertEqual(qcore.run(c, 20, noise=twice), {"1": 20})
        # Damping then a flip differs from a flip then damping.
        decay_flip = qcore.NoiseModel()
        decay_flip.add_amplitude_damping(1.0)
        decay_flip.add_pauli([("X", 1.0)])
        self.assertEqual(qcore.run(c, 20, noise=decay_flip), {"1": 20})
        flip_decay = qcore.NoiseModel()
        flip_decay.add_pauli([("X", 1.0)])
        flip_decay.add_amplitude_damping(1.0)
        self.assertEqual(qcore.run(c, 20, noise=flip_decay), {"0": 20})
        # `measure` (before it) and `reset` (after it).
        m = qcore.NoiseModel()
        m.add_pauli([("X", 1.0)], gates=["measure"])
        self.assertEqual(qcore.run(c, 20, noise=m), {"0": 20})
        r = qcore.Circuit(1, 1)
        r.h(0)
        r.reset(0)
        r.measure(0, 0)
        m.add_pauli([("X", 1.0)], gates=["reset"])
        for method in ("statevector", "mps", "stabilizer", "density_matrix"):
            self.assertEqual(qcore.run(r, 20, noise=m, method=method), {"0": 20}, method)
        s = qcore.Session(1, noise=m)
        self.assertTrue(s.measure(0))                           # |0>, flipped before
        # Three-qubit errors on `mcphase`, up to 8 qubits.
        mcz = qcore.Circuit(3, 3)
        mcz.mcz([0, 1, 2])
        mcz.measure_all()
        p = qcore.NoiseModel()
        p.add_pauli([("XIX", 1.0)], gates=["mcphase"])
        self.assertEqual(qcore.run(mcz, 20, noise=p), {"101": 20})
        p.add_depolarizing(0.1, num_qubits=8, gates=["mcphase"])
        with self.assertRaises(ValueError):
            p.add_depolarizing(0.1, num_qubits=9)
        with self.assertRaises(ValueError):
            p.add_pauli([("X", 0.1)], gates=["mcphase"])
        with self.assertRaises(ValueError):
            p.add_depolarizing(0.1, num_qubits=2, gates=["measure"])

    def test_readout_per_qubit(self):
        c = qcore.Circuit(3, 3)
        c.x(0)
        c.measure_all()
        noise = qcore.NoiseModel()
        noise.add_readout(1.0, 1.0)                             # every qubit flipped
        noise.add_readout(0.0, 1.0, qubits=[2])                 # qubit 2 keeps its 0
        noise.add_readout(0.0, 0.0, qubits=[1])                 # ideal: ignored, as Aer
        for method in ("statevector", "mps", "stabilizer", "density_matrix"):
            self.assertEqual(qcore.run(c, 20, noise=noise, method=method), {"010": 20}, method)
        with self.assertRaises(ValueError):
            noise.add_readout(0.1, 0.1, qubits=[0, 1])          # correlated: not supported

    def test_composed_errors_match_aer(self):
        """Thermal relaxation and depolarizing on the same gates, composed in call order
        by both, plus a qubit-specific chain and a per-qubit readout error."""
        from qiskit_aer.noise import (NoiseModel, ReadoutError, depolarizing_error,
                                      pauli_error, thermal_relaxation_error)

        one = ["h", "rx", "ry", "rz", "p"]
        qc = transpile(random_circuit(3, 4, max_operands=2, seed=21),
                       basis_gates=one + ["cx", "cz", "swap", "cp"], optimization_level=0)
        qc.measure_all()
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(thermal_relaxation_error(40.0, 25.0, 6.0), one)
        aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.04, 1), one)
        aer_noise.add_quantum_error(pauli_error([("X", 0.2), ("I", 0.8)]), one, [1])
        aer_noise.add_readout_error(ReadoutError([[0.9, 0.1], [0.2, 0.8]]), [2])
        shots = 20_000
        aer = AerSimulator(noise_model=aer_noise).run(qc, shots=shots, seed_simulator=6).result().get_counts()
        noise = qcore.NoiseModel()
        noise.add_thermal_relaxation(40.0, 25.0, 6.0, gates=one)
        noise.add_depolarizing(0.04, gates=one)
        noise.add_pauli([("X", 0.2)], gates=one, qubits=[1])
        noise.add_readout(0.1, 0.2, qubits=[2])
        ours = qcore.run(qcore.from_qasm3(qasm3.dumps(qc)), shots, seed=6, noise=noise)
        for key in set(aer) | set(ours):
            a, b = aer.get(key, 0) / shots, ours.get(key, 0) / shots
            p = (a + b) / 2
            self.assertLessEqual(abs(a - b), 6 * math.sqrt(2 * p * (1 - p) / shots) + 1e-9, key)

    def test_two_qubit_kraus_and_excited_population(self):
        g, shots = 0.3, 20_000
        k0 = np.eye(4, dtype=complex)
        k0[3, 3] = math.sqrt(1 - g)
        k1 = np.zeros((4, 4), dtype=complex)
        k1[0, 3] = math.sqrt(g)                                 # |11> -> |00>
        noise = qcore.NoiseModel()
        noise.add_kraus([k0, k1], gates=["cx"])
        bell = qcore.Circuit(3, 3)
        bell.h(0)
        bell.cx(0, 2)                                           # distant qubits
        bell.measure_all()
        for method in ("statevector", "mps"):
            counts = qcore.run(bell, shots, seed=4, noise=noise, method=method)
            self.assertEqual(set(counts) - {"000", "101"}, set(), method)
            p = (1 - g) / 2
            sigma = math.sqrt(p * (1 - p) / shots)
            self.assertLess(abs(counts.get("101", 0) / shots - p), 5 * sigma, method)
        # Long after T1, every qubit sits at the excited-state population.
        noise = qcore.NoiseModel()
        noise.add_thermal_relaxation(10.0, 15.0, 400.0, excited_state_population=0.2)
        c = qcore.Circuit(1, 1)
        c.x(0)
        c.measure(0, 0)
        counts = qcore.run(c, shots, seed=5, noise=noise)
        sigma = math.sqrt(0.2 * 0.8 / shots)
        self.assertLess(abs(counts.get("1", 0) / shots - 0.2), 5 * sigma)

    def test_params_bind_and_unbound_error(self):
        c = qcore.Circuit(1)
        c.rx(2.0 * qcore.Param(0), 0)
        self.assertEqual(c.num_params, 1)
        with self.assertRaises(ValueError):
            qcore.statevector(c)
        with self.assertRaises(ValueError):
            c.bind([])
        bound = c.bind([math.pi / 2])  # Rx(π) maps |0⟩ to −i|1⟩
        self.assertAlmostEqual(qcore.expectation(bound, [("Z", 1.0)]), -1.0, places=12)

    def test_builder_errors_are_value_errors(self):
        c = qcore.Circuit(2)
        with self.assertRaises(ValueError):
            c.cx(0, 2)
        with self.assertRaises(ValueError):
            c.rz("not an angle", 0)
        with self.assertRaises(ValueError):
            qcore.expectation(c, [("ZQ", 1.0)])

    def test_expectation_matches_qiskit_on_a_mixed_state(self):
        ours = qcore.Circuit(3)
        ours.ry(0.4, 0)
        ours.rx(1.3, 1)
        ours.cx(0, 2)
        ours.s(2)
        ours.h(1)
        ours.cx(1, 0)
        theirs = Statevector(qcore.statevector(ours))
        for label in ["ZII", "IXY", "YZX", "XXX", "IYI"]:
            want = theirs.expectation_value(SparsePauliOp(label)).real
            self.assertAlmostEqual(qcore.expectation(ours, [(label, 1.0)]), want, places=10)


class SparseTermTests(unittest.TestCase):
    """Sparse `(letters, qubits, coeff)` terms: Qiskit's `from_sparse_list` order, the
    same values as the dense labels on every method, and errors for bad terms."""

    SPARSE = [("XZ", [1, 4], 0.7), ("YY", [3, 0], -1.2), ("Z", [2], 0.4), ("", [], 0.3)]
    METHODS = ["statevector", "mps", "density_matrix", "stabilizer"]

    @staticmethod
    def dense(n, terms):
        """The dense labels, written out apart from qcore: qubit q is character n-1-q."""
        out = []
        for letters, qubits, coeff in terms:
            chars = ["I"] * n
            for ch, q in zip(letters, qubits):
                chars[n - 1 - q] = ch
            out.append(("".join(chars), coeff))
        return out

    @staticmethod
    def clifford(n):
        c = qcore.Circuit(n)
        for q in range(n):
            c.h(q)
            if q % 2:
                c.s(q)
        for q in range(n - 1):
            c.cx(q, q + 1)
        c.cz(0, n - 1)
        return c

    def test_label_order_matches_qiskit_from_sparse_list(self):
        theirs = SparsePauliOp.from_sparse_list(self.SPARSE, num_qubits=5)
        dense = self.dense(5, self.SPARSE)
        self.assertEqual([str(p) for p in theirs.paulis], [label for label, _ in dense])
        c = qcore.Circuit(5)
        for q, angle in enumerate([0.3, 1.1, -0.7, 2.0, 0.5]):
            c.ry(angle, q)
            c.rz(angle / 2, q)
        for q in range(4):
            c.cx(q, q + 1)
        want = Statevector(qcore.statevector(c)).expectation_value(theirs).real
        self.assertLess(abs(qcore.expectation(c, self.SPARSE) - want), TOLERANCE)

    def test_sparse_terms_equal_dense_labels_on_every_method(self):
        n = 5
        c = self.clifford(n)
        dense = self.dense(n, self.SPARSE)
        mixed = self.SPARSE[:2] + dense[2:]
        self.assertAlmostEqual(qcore.expectation(c, self.SPARSE), qcore.expectation(c, dense), delta=1e-12)
        for method in self.METHODS:
            s = qcore.Session(n, seed=1, method=method)
            s.apply(c)
            want = s.expectation(dense)
            self.assertAlmostEqual(s.expectation(self.SPARSE), want, delta=1e-12, msg=method)
            self.assertAlmostEqual(s.expectation(mixed), want, delta=1e-12, msg=method)
            values = s.expectation_values(self.SPARSE)
            self.assertEqual(values, [s.expectation([t]) for t in dense], method)
            self.assertAlmostEqual(sum(values), want, delta=1e-12, msg=method)
            e = qcore.estimate(c, self.SPARSE, 300, seed=2, method=method)
            self.assertEqual(e, qcore.estimate(c, dense, 300, seed=2, method=method), method)
        self.assertEqual(qcore.Session(2).expectation_values([]), [])

    def test_wide_stabilizer_and_mps_sessions_take_sparse_terms(self):
        n = 200
        s = qcore.Session(n, seed=4, method="stabilizer")
        ghz = qcore.Circuit(n)
        ghz.h(0)
        for q in range(1, n):
            ghz.cx(q - 1, q)
        s.apply(ghz)
        checks = [("ZZ", [q, q + 1], 1.0) for q in range(0, n - 1, 37)]
        self.assertEqual(s.expectation_values(checks), [1.0] * len(checks))
        self.assertEqual(s.expectation([("X" * n, range(n), 1.0), ("Z", [n - 1], 2.0)]), 1.0)
        self.assertEqual(s.expectation([("ZZ", np.array([0, n - 1]), 1.0)]),
                         s.expectation([("Z" + "I" * (n - 2) + "Z", 1.0)]))
        mps = qcore.Session(n, method="mps")
        mps.apply(ghz)
        values = mps.expectation_values(checks)
        self.assertEqual(len(values), len(checks))
        for v in values:
            self.assertAlmostEqual(v, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            mps.expectation([("X" * n, range(n), 1.0), ("Z", [n - 1], 2.0)]), 1.0, delta=1e-12
        )
        self.assertEqual(mps.expectation([("ZZ", [0, n - 1], 1.0)]),
                         mps.expectation([("Z" + "I" * (n - 2) + "Z", 1.0)]))

    def test_bad_sparse_terms_are_errors(self):
        def bad(n):
            return {
                "2 letters but 1 qubits": ("ZZ", [0], 1.0),
                f"qubit {n} out of range for {n} qubits": ("Z", [n], 1.0),
                "qubit 1 appears twice": ("ZX", [1, 1], 1.0),
                "qubit -1 in a sparse Pauli term is negative": ("Z", [-1], 1.0),
                "may only contain I, X, Y, Z": ("Q", [0], 1.0),
            }

        c = qcore.Circuit(3)
        calls = [(3, lambda t: qcore.expectation(c, t)), (3, lambda t: qcore.estimate(c, t, 10))]
        for n, method in [(3, "statevector"), (3, "stabilizer"), (70, "stabilizer"), (70, "mps")]:
            s = qcore.Session(n, method=method)
            calls += [(n, s.expectation), (n, s.expectation_values)]
        for n, call in calls:
            for message, term in bad(n).items():
                with self.assertRaisesRegex(ValueError, message):
                    call([term])
        with self.assertRaises(TypeError):
            qcore.expectation(c, [("Z", "0", 1.0)])


class EstimateTests(unittest.TestCase):
    TERMS = [("ZI", 0.8), ("IX", -0.6), ("YZ", 1.3), ("II", 0.25)]

    def tilted(self):
        c = qcore.Circuit(2)
        c.ry(0.7, 0)
        c.rz(0.4, 0)
        c.rx(1.1, 1)
        c.cx(0, 1)
        c.ry(-0.3, 1)
        return c

    def test_estimate_is_close_to_the_exact_value_and_reproducible(self):
        c = self.tilted()
        exact = qcore.expectation(c, self.TERMS)
        e = qcore.estimate(c, self.TERMS, 4000, seed=3)
        self.assertEqual(set(e), {"value", "std_error", "groups", "shots", "group_shots"})
        self.assertEqual((e["groups"], e["shots"]), (2, 4000))  # ZI+IX, then YZ
        self.assertEqual(e["group_shots"], [4000, 4000])
        self.assertLess(abs(e["value"] - exact), 5 * e["std_error"])
        self.assertEqual(e, qcore.estimate(c, self.TERMS, 4000, seed=3))
        self.assertNotEqual(e, qcore.estimate(c, self.TERMS, 4000, seed=4))

    def test_noise_and_methods(self):
        bell = qcore.Circuit(2)
        bell.h(0)
        bell.cx(0, 1)
        noise = qcore.NoiseModel()
        noise.add_readout(0.1, 0.1)
        # Each bit flips with probability 0.1; ZZ survives with (1 - 2·0.1)².
        e = qcore.estimate(bell, [("ZZ", 1.0)], 20_000, seed=1, noise=noise)
        self.assertLess(abs(e["value"] - 0.64), 5 * e["std_error"])
        for method in ("stabilizer", "mps"):
            e = qcore.estimate(bell, [("XX", 1.0), ("ZZ", 1.0)], 10, method=method)
            self.assertEqual((e["value"], e["std_error"]), (2.0, 0.0), method)

    def test_allocation_and_grouping(self):
        c = self.tilted()
        exact = qcore.expectation(c, self.TERMS)
        default = qcore.estimate(c, self.TERMS, 500, seed=2)
        explicit = qcore.estimate(c, self.TERMS, 500, seed=2, allocation="equal", grouping="term_order")
        self.assertEqual(default, explicit)
        for allocation in ("weighted", "variance"):
            for grouping in ("term_order", "largest_first"):
                e = qcore.estimate(c, self.TERMS, 4000, seed=5, allocation=allocation, grouping=grouping)
                self.assertEqual(e["shots"], 4000)
                self.assertEqual(sum(e["group_shots"]), 4000)  # the total, not per group
                self.assertLess(abs(e["value"] - exact), 5 * e["std_error"])
                again = qcore.estimate(c, self.TERMS, 4000, seed=5, allocation=allocation, grouping=grouping)
                self.assertEqual(e, again)
        # Σ|c|: ZI+IX 1.4, YZ 1.3; 3996 spare shots → 2072 + 1924, plus 2 each.
        e = qcore.estimate(c, self.TERMS, 4000, seed=5, allocation="weighted")
        self.assertEqual(e["group_shots"], [2074, 1926])
        # By |c|: YZ first; ZI conflicts with it on qubit 1 and IX on qubit 0, so the
        # groups are YZ, then ZI+IX.
        e = qcore.estimate(c, self.TERMS, 4000, seed=5, allocation="weighted", grouping="largest_first")
        self.assertEqual(e["group_shots"], [1926, 2074])

    def test_errors(self):
        c = self.tilted()
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 1)
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 3, allocation="weighted")  # 2 groups need 4
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 100, allocation="optimal")
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 100, grouping="colouring")
        with self.assertRaises(ValueError):
            qcore.estimate(c, [("Z", 1.0)], 10)
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 10, method="density")
        with self.assertRaises(ValueError):
            qcore.estimate(c, self.TERMS, 10, max_bond=4)
        m = qcore.Circuit(2, 2)
        m.h(0)
        m.measure_all()
        with self.assertRaises(ValueError):
            qcore.estimate(m, self.TERMS, 10)


class NumpyTests(unittest.TestCase):
    def check_array(self, a, dtype, shape):
        self.assertIsInstance(a, np.ndarray)
        self.assertEqual(a.dtype, np.dtype(dtype))
        self.assertEqual(a.shape, shape)

    def test_dtypes_and_shapes(self):
        c = qcore.Circuit(3)
        c.h(0)
        c.cx(0, 2)
        self.check_array(qcore.statevector(c), np.complex128, (8,))
        s = qcore.Session(3, seed=5)
        s.apply(c)
        self.check_array(s.statevector(), np.complex128, (8,))
        self.check_array(s.probabilities(), np.float64, (8,))
        shots = s.sample(1000)
        self.check_array(shots, np.int64, (1000,))
        self.check_array(s.sample(0), np.int64, (0,))
        # Indices feed straight into NumPy: only |000> and |101> occur.
        hist = np.bincount(shots, minlength=8)
        self.assertEqual(hist.sum(), 1000)
        self.assertEqual(set(np.flatnonzero(hist)), {0b000, 0b101})
        np.testing.assert_allclose(s.probabilities(), np.abs(s.statevector()) ** 2, atol=1e-12)

    def test_arrays_are_independent_copies(self):
        s = qcore.Session(1)
        sv = s.statevector()
        sv[0] = 0
        self.assertEqual(s.probabilities()[0], 1.0)


class MpsTests(unittest.TestCase):
    """The matrix-product-state backend through `run`, `run_mps` and `Session`."""

    @staticmethod
    def ghz(n, measured=True):
        c = qcore.Circuit(n, n if measured else 0)
        c.h(0)
        for q in range(1, n):
            c.cx(q - 1, q)
        if measured:
            c.measure_all()
        return c

    def test_sessions_wider_than_64_qubits_take_any_observable(self):
        n = 100
        theta = [0.1 + 0.37 * q for q in range(n)]
        c = qcore.Circuit(n)
        for q in range(n):
            c.ry(theta[q], q)
        s = qcore.Session(n, method="mps")
        s.apply(c)
        want = math.sin(theta[0]) * math.cos(theta[50]) * math.sin(theta[n - 1])
        sparse = ("XZX", [0, 50, n - 1], 1.0)
        dense = ("X" + "I" * (n - 52) + "Z" + "I" * 49 + "X", 1.0)
        self.assertAlmostEqual(s.expectation([sparse]), want, delta=1e-12)
        self.assertEqual(s.expectation([sparse]), s.expectation([dense]))
        values = s.expectation_values([sparse, ("Y", [7], 2.0)])
        self.assertEqual(values[0], s.expectation([sparse]))
        self.assertAlmostEqual(values[1], 0.0, delta=1e-12)
        with self.assertRaisesRegex(ValueError, "may only contain I, X, Y, Z"):
            s.expectation([("Q" * n, 1.0)])

    def test_run_with_the_mps_method(self):
        counts = qcore.run(self.ghz(300), 200, seed=3, method="mps")
        self.assertEqual(set(counts), {"0" * 300, "1" * 300})
        self.assertEqual(sum(counts.values()), 200)
        small = self.ghz(4)
        self.assertEqual(qcore.run(small, 500, seed=4, method="mps", max_bond=8),
                         qcore.run(small, 500, seed=4, method="mps"))
        with self.assertRaises(ValueError):
            qcore.run(small, 10, max_bond=4)
        with self.assertRaises(ValueError):
            qcore.run(small, 10, method="stabilizer", truncation_threshold=1e-10)
        with self.assertRaises(ValueError):
            qcore.run(small, 10, method="mps", truncation_threshold=1.5)

    def test_run_auto_reports_the_method_it_ran(self):
        # Clifford: the stabilizer, also past the state vector's limit.
        counts, method = qcore.run_auto(self.ghz(300), 100, seed=2)
        self.assertEqual(method, "stabilizer")
        self.assertEqual(counts, qcore.run(self.ghz(300), 100, seed=2, method="stabilizer"))
        # Not Clifford, small: the state vector.
        small = qcore.Circuit(3, 3)
        small.ry(0.3, 0)
        small.cx(0, 1)
        small.cx(1, 2)
        small.measure_all()
        counts, method = qcore.run_auto(small, 500, seed=5)
        self.assertEqual(method, "statevector")
        self.assertEqual(counts, qcore.run(small, 500, seed=5))
        self.assertEqual(counts, qcore.run(small, 500, seed=5, method="auto"))
        # Not Clifford, 24 qubits, low entanglement: MPS.
        tilted = qcore.Circuit(24, 24)
        tilted.ry(0.3, 0)
        for q in range(23):
            tilted.cx(q, q + 1)
        tilted.measure_all()
        counts, method = qcore.run_auto(tilted, 200, seed=6)
        self.assertEqual(method, "mps")
        self.assertEqual(counts, qcore.run(tilted, 200, seed=6, method="mps"))
        # Kraus noise rules out the stabilizer.
        noise = qcore.NoiseModel()
        noise.add_amplitude_damping(0.05)
        counts, method = qcore.run_auto(self.ghz(4), 300, seed=7, noise=noise)
        self.assertEqual(method, "statevector")
        self.assertEqual(counts, qcore.run(self.ghz(4), 300, seed=7, noise=noise))
        with self.assertRaises(ValueError):
            qcore.run(small, 10, method="auto", max_bond=8)
        with self.assertRaises(ValueError):
            qcore.Session(2, method="auto")
        with self.assertRaises(ValueError):
            qcore.estimate(qcore.Circuit(1), [("Z", 1.0)], 10, method="auto")

    def test_run_mps_reports_truncation(self):
        counts, report = qcore.run_mps(self.ghz(50), 100, seed=1)
        self.assertEqual(set(counts), {"0" * 50, "1" * 50})
        self.assertEqual(report["truncations"], 0)
        self.assertEqual(report["max_bond"], 2)
        self.assertEqual(report["fidelity_lower_bound"], 1.0)
        counts, report = qcore.run_mps(self.ghz(2), 100, seed=1, max_bond=1)
        self.assertAlmostEqual(report["discarded_weight"], 0.5, places=12)
        self.assertAlmostEqual(report["fidelity_lower_bound"], 0.5, places=12)
        self.assertEqual(len(counts), 1)
        self.assertEqual(set(report), {"discarded_weight", "fidelity_lower_bound",
                                       "max_bond", "truncations"})

    def test_noisy_mps_run(self):
        bell = self.ghz(2)
        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.1, num_qubits=2)
        counts = qcore.run(bell, 2000, seed=1, noise=noise, method="mps")
        self.assertGreater(counts.get("01", 0) + counts.get("10", 0), 0)

    def test_small_mps_sessions_match_state_vector_sessions(self):
        layer = qcore.Circuit(3)
        for q in range(3):
            layer.h(q)
            layer.rz(0.3 * (q + 1), q)
        layer.cx(0, 2)
        layer.cp(0.7, 2, 1)
        sv, mps = qcore.Session(3, seed=8), qcore.Session(3, seed=8, method="mps")
        for s in (sv, mps):
            s.apply(layer)
        np.testing.assert_allclose(mps.statevector(), sv.statevector(), atol=1e-12)
        np.testing.assert_allclose(mps.probabilities(), sv.probabilities(), atol=1e-12)
        self.assertAlmostEqual(mps.probability(2), sv.probability(2), places=12)
        terms = [("XZY", 0.5), ("ZIZ", -1.0)]
        self.assertAlmostEqual(mps.expectation(terms), sv.expectation(terms), places=12)
        self.assertEqual([mps.measure(q) for q in range(3)], [sv.measure(q) for q in range(3)])
        self.assertIsNone(sv.truncation())
        # The default threshold may drop rounding-level singular values, nothing more.
        self.assertLess(mps.truncation()["discarded_weight"], 1e-14)
        hist = np.bincount(mps.sample(1000), minlength=8)
        self.assertEqual(hist.sum(), 1000)

    def test_large_mps_session(self):
        n = 150
        s = qcore.Session(n, seed=2, method="mps", max_bond=16)
        s.apply(self.ghz(n, measured=False))
        self.assertAlmostEqual(s.probability(n - 1), 0.5, places=12)
        first = s.measure(75)
        self.assertEqual({s.measure(q) for q in range(0, n, 10)}, {first})
        self.assertEqual(s.truncation()["max_bond"], 2)
        with self.assertRaises(ValueError):
            s.probabilities()
        with self.assertRaises(ValueError):
            s.sample(1)
        with self.assertRaises(ValueError):
            qcore.Session(2, method="auto")
        with self.assertRaises(ValueError):
            qcore.Session(2, max_bond=4)
        with self.assertRaises(ValueError):
            qcore.Session(2, method="stabilizer", max_bond=4)


class StabilizerSessionTests(unittest.TestCase):
    @staticmethod
    def clifford_layer(n):
        c = qcore.Circuit(n)
        for q in range(n):
            c.h(q)
            c.s(q) if q % 2 else c.sdg(q)
        for q in range(n - 1):
            c.cx(q, q + 1)
        c.cz(0, n - 1)
        c.ry(math.pi / 2, 1)
        return c

    def test_peeks_match_state_vector_sessions(self):
        layer = self.clifford_layer(4)
        sv, st = qcore.Session(4, seed=3), qcore.Session(4, seed=3, method="stabilizer")
        for s in (sv, st):
            s.apply(layer)
        np.testing.assert_allclose(st.probabilities(), sv.probabilities(), atol=1e-12)
        self.assertEqual(st.probabilities().dtype, np.float64)
        psi = sv.statevector()
        first = psi[np.flatnonzero(np.abs(psi) > 1e-9)[0]]
        amps = st.statevector()
        self.assertEqual(amps.dtype, np.complex128)
        # Same state; the stabilizer makes its first nonzero amplitude real and positive.
        np.testing.assert_allclose(amps, psi * np.conj(first) / abs(first), atol=1e-12)
        np.testing.assert_allclose(st.density_matrix(), sv.density_matrix(), atol=1e-12)
        for q in range(4):
            self.assertAlmostEqual(st.probability(q), sv.probability(q), places=12)
        terms = [("XZYI", 0.5), ("ZIZZ", -1.0), ("YYXX", 0.25)]
        self.assertAlmostEqual(st.expectation(terms), sv.expectation(terms), places=12)
        self.assertIsNone(st.truncation())
        self.assertEqual(st.sample(5).dtype, np.int64)

    def test_peeks_do_not_change_later_outcomes(self):
        def play(peek):
            s = qcore.Session(5, seed=9, method="stabilizer")
            out = []
            for _ in range(4):
                s.apply(self.clifford_layer(5))
                if peek:
                    s.probabilities(), s.statevector(), s.probability(2)
                    s.expectation([("XXXXX", 1.0)])
                out += [s.measure(q) for q in range(5)]
            return out

        self.assertEqual(play(True), play(False))

    def test_large_sessions_and_errors(self):
        n = 500
        s = qcore.Session(n, seed=4, method="stabilizer")
        ghz = qcore.Circuit(n)
        ghz.h(0)
        for q in range(1, n):
            ghz.cx(q - 1, q)
        s.apply(ghz)
        self.assertEqual(s.expectation([("X" * n, 1.0), ("Z" + "I" * (n - 2) + "Z", 2.0)]), 3.0)
        self.assertEqual(s.probability(n - 1), 0.5)
        with self.assertRaises(ValueError):
            s.probabilities()
        with self.assertRaises(ValueError):
            s.sample(1)
        with self.assertRaises(ValueError):
            s.expectation([("Q" * n, 1.0)])
        t = qcore.Circuit(n)
        t.t(0)
        with self.assertRaisesRegex(ValueError, "op 0 is not a Clifford operation"):
            s.apply(t)
        self.assertEqual(s.probability(0), 0.5)  # unchanged by the refused circuit
        kraus = qcore.NoiseModel()
        kraus.add_amplitude_damping(0.1)
        with self.assertRaisesRegex(ValueError, "only Pauli gate errors and readout errors"):
            qcore.Session(2, method="stabilizer", noise=kraus)
        with self.assertRaises(ValueError):
            qcore.Session(10_001, method="stabilizer")


class DensityMatrixTests(unittest.TestCase):
    BASIS = ["h", "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]

    def circuit(self, n, seed):
        qc = transpile(random_circuit(n, 5, max_operands=2, seed=seed), basis_gates=self.BASIS,
                       optimization_level=0)
        return qc, qcore.from_qasm3(qasm3.dumps(qc))

    def test_noiseless_density_matrix_is_the_pure_state(self):
        _, c = self.circuit(4, 3)
        psi = qcore.statevector(c)
        rho = qcore.density_matrix(c)
        self.assertEqual(rho.shape, (16, 16))
        self.assertEqual(rho.dtype, np.complex128)
        self.assertLess(float(np.max(np.abs(rho - np.outer(psi, psi.conj())))), 1e-12)

    def test_noisy_density_matrix_matches_aer(self):
        from qiskit_aer.noise import NoiseModel, depolarizing_error, kraus_error, thermal_relaxation_error

        qc, c = self.circuit(3, 21)
        g = 0.2
        k0 = np.eye(4, dtype=complex)
        k0[3, 3] = math.sqrt(1 - g)
        k1 = np.zeros((4, 4), dtype=complex)
        k1[0, 3] = math.sqrt(g)
        aer_noise = NoiseModel()
        aer_noise.add_all_qubit_quantum_error(thermal_relaxation_error(40.0, 25.0, 6.0),
                                              ["h", "rx", "ry", "rz", "p"])
        # Both errors on cx, composed in this order (M9).
        aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.08, 2), ["cx", "cz", "swap", "cp"])
        aer_noise.add_all_qubit_quantum_error(kraus_error([k0, k1]), ["cx"])
        dm = qc.copy()
        dm.save_density_matrix()
        sim = AerSimulator(method="density_matrix", noise_model=aer_noise)
        want = np.asarray(sim.run(dm).result().data()["density_matrix"])

        noise = qcore.NoiseModel()
        noise.add_thermal_relaxation(40.0, 25.0, 6.0)
        noise.add_depolarizing(0.08, num_qubits=2)
        noise.add_kraus([k0, k1], gates=["cx"])
        rho = qcore.density_matrix(c, noise=noise)
        self.assertLess(float(np.max(np.abs(rho - want))), TOLERANCE)
        session = qcore.Session(3, seed=1, noise=noise, method="density_matrix")
        session.apply(c)
        self.assertLess(float(np.max(np.abs(session.density_matrix() - want))), TOLERANCE)
        labels = [("ZZI", 0.5), ("XYZ", 1.0), ("IIX", -0.3)]
        op = SparsePauliOp([lab for lab, _ in labels], [w for _, w in labels]).to_matrix()
        self.assertLess(abs(session.expectation(labels) - float(np.trace(want @ op).real)), TOLERANCE)
        with self.assertRaises(ValueError):
            session.statevector()

    def test_counts_follow_rho_and_repeat_per_seed(self):
        qc, c = self.circuit(3, 5)
        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.05)
        noise.add_readout(0.02, 0.04)
        probs = np.real(np.diag(qcore.density_matrix(c, noise=noise)))
        qc.measure_all()
        c = qcore.from_qasm3(qasm3.dumps(qc))
        shots = 20_000
        counts = qcore.run(c, shots, seed=7, noise=noise, method="density_matrix")
        self.assertEqual(counts, qcore.run(c, shots, seed=7, noise=noise, method="density_matrix"))
        confusion = np.array([[0.98, 0.02], [0.04, 0.96]])
        for read in range(8):
            p = sum(probs[t] * np.prod([confusion[(t >> q) & 1][(read >> q) & 1] for q in range(3)])
                    for t in range(8))
            got = counts.get(format(read, "03b"), 0) / shots
            self.assertLess(abs(got - p), 5 * math.sqrt(p * (1 - p) / shots) + 1e-9, read)
        est = qcore.estimate(self.circuit(3, 5)[1], [("ZZZ", 1.0)], 4000, seed=2,
                             method="density_matrix")
        self.assertIn("value", est)

    def test_limits_and_errors(self):
        with self.assertRaises(ValueError):
            qcore.density_matrix(qcore.Circuit(15))
        big = qcore.Circuit(13, 13)
        big.measure_all()
        with self.assertRaises(ValueError):
            qcore.run(big, 1, method="density_matrix")
        with self.assertRaises(ValueError):
            qcore.Session(1, method="density_matrix", max_bond=4)
        measured = qcore.Circuit(1, 1)
        measured.measure(0, 0)
        with self.assertRaises(ValueError):
            qcore.density_matrix(measured)


def stub_signature(node):
    """Parameter names and literal defaults of a stub `def`, without `self`/`cls`."""
    args = node.args.posonlyargs + node.args.args
    defaults = [None] * (len(args) - len(node.args.defaults)) + node.args.defaults
    params = [(a.arg, inspect.Parameter.empty if d is None else ast.literal_eval(d))
              for a, d in zip(args, defaults)]
    if params and params[0][0] in ("self", "cls"):
        params = params[1:]
    params += [(a.arg, inspect.Parameter.empty if d is None else ast.literal_eval(d))
               for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)]
    if node.args.kwarg:
        params.append((node.args.kwarg.arg, inspect.Parameter.empty))
    return params


def runtime_signature(obj):
    return [(p.name, p.default) for p in inspect.signature(obj).parameters.values()
            if p.name != "self"]


class RunMemoryTests(unittest.TestCase):
    """`run(..., memory=True)`: every shot's bits in clbit and draw order (#121)."""

    METHODS = ("statevector", "stabilizer", "mps", "density_matrix", "auto")

    @staticmethod
    def mid_circuit():
        c = qcore.Circuit(3, 4)  # clbit 3 never written
        c.h(0)
        c.cx(0, 1)
        c.measure(1, 0)
        c.reset(1)
        c.x(1)
        c.measure(0, 1)
        c.measure(1, 2)
        c.h(2)
        c.measure(2, 0)
        return c

    @staticmethod
    def noise():
        n = qcore.NoiseModel()
        n.add_pauli([("X", 0.2)], gates=["h", "x"])
        n.add_readout(0.1, 0.05)
        return n

    @staticmethod
    def histogram(bits):
        out = {}
        for row in bits:
            key = "".join(str(int(b)) for b in reversed(row))
            out[key] = out.get(key, 0) + 1
        return out

    def test_rows_tally_to_the_counts_on_every_method(self):
        for method in self.METHODS:
            for noise in (None, self.noise()):
                with self.subTest(method=method, noisy=noise is not None):
                    c = self.mid_circuit()
                    plain = qcore.run(c, 300, seed=4, noise=noise, method=method)
                    counts, bits = qcore.run(c, 300, seed=4, noise=noise, method=method, memory=True)
                    self.assertEqual(counts, plain)
                    self.assertEqual(self.histogram(bits), plain)
                    self.assertGreater(len(plain), 1)
                    self.assertEqual(bits.shape, (300, 4))
                    self.assertEqual(bits.dtype, np.uint8)
                    self.assertTrue(np.all(bits[:, 3] == 0))  # never written

    def test_columns_are_clbits(self):
        c = qcore.Circuit(3, 3)
        c.x(2)
        c.h(0)
        c.measure_all()
        _, bits = qcore.run(c, 40, seed=2, memory=True)
        np.testing.assert_array_equal(bits[:, 2], 1)
        np.testing.assert_array_equal(bits[:, 1], 0)
        self.assertEqual(set(bits[:, 0].tolist()), {0, 1})

    def test_rows_are_in_draw_order(self):
        # With mid-circuit measurement every shot draws as if it ran alone on one stream,
        # so the shots of a shorter run are the first rows of a longer one; reversed or
        # sorted rows would keep the histogram but fail here. The Rust tests check the
        # order against per-shot runs (crates/qcore-rt/tests/run_memory.rs).
        c = self.mid_circuit()
        for method in ("statevector", "stabilizer", "density_matrix"):
            with self.subTest(method=method):
                _, bits = qcore.run(c, 50, seed=8, noise=self.noise(), method=method, memory=True)
                _, longer = qcore.run(c, 80, seed=8, noise=self.noise(), method=method, memory=True)
                np.testing.assert_array_equal(longer[:50], bits)
                self.assertGreater(len({r.tobytes() for r in bits[:10]}), 1)

    def test_zero_shots_and_zero_clbits(self):
        c = qcore.Circuit(2, 2)
        c.measure_all()
        counts, bits = qcore.run(c, 0, memory=True)
        self.assertEqual((counts, bits.shape), ({}, (0, 2)))
        d = qcore.Circuit(1)
        d.h(0)
        counts, bits = qcore.run(d, 3, memory=True)
        self.assertEqual((counts, bits.shape), ({"": 3}, (3, 0)))

    def test_without_memory_the_return_is_unchanged(self):
        c = self.mid_circuit()
        self.assertIsInstance(qcore.run(c, 10), dict)
        self.assertIsInstance(qcore.run(c, 10, memory=False), dict)


class MappedApplyTests(unittest.TestCase):
    """`Session.apply(circuit, qubits=...)` on every method."""

    METHODS = ("statevector", "stabilizer", "mps", "density_matrix")
    MAP = [4, 2, 5]  # no circuit qubit keeps its index

    @staticmethod
    def build(c, q):
        c.h(q[0])
        c.cx(q[0], q[2])
        c.s(q[1])
        c.swap(q[1], q[0])
        c.measure(q[1], 0)
        c.reset(q[2])
        c.h(q[2])
        c.cz(q[2], q[0])
        c.measure(q[0], 2)
        c.measure(q[2], 1)

    @staticmethod
    def noise():
        model = qcore.NoiseModel()
        model.add_pauli([("X", 0.2)], gates=["h", "s"], qubits=[5])
        model.add_depolarizing(0.1, num_qubits=2, gates=["cx", "cz", "swap"], qubits=[2, 4])
        model.add_readout(0.2, 0.1, qubits=[4])
        return model

    def test_mapped_apply_matches_the_full_width_circuit(self):
        narrow, wide = qcore.Circuit(3, 4), qcore.Circuit(6, 4)
        self.build(narrow, [0, 1, 2])
        self.build(wide, self.MAP)
        for method in self.METHODS:
            for noise in (None, self.noise()):
                mapped = qcore.Session(6, seed=5, noise=noise, method=method)
                full = qcore.Session(6, seed=5, noise=noise, method=method)
                for _ in range(20):
                    bits = mapped.apply(narrow, qubits=self.MAP)
                    self.assertEqual(len(bits), 4)
                    self.assertFalse(bits[3])  # never measured into
                    self.assertEqual(bits, full.apply(wide), method)
                np.testing.assert_array_equal(mapped.probabilities(), full.probabilities())
                np.testing.assert_array_equal(mapped.sample(32), full.sample(32))

    def test_noise_rules_name_session_qubits(self):
        model = qcore.NoiseModel()
        model.add_pauli([("X", 1.0)], gates=["x"], qubits=[3])
        flip = qcore.Circuit(1)
        flip.x(0)
        for method in self.METHODS:
            s = qcore.Session(4, noise=model, method=method)
            s.apply(flip, qubits=[3])  # undone by the certain error on session qubit 3
            s.apply(flip, qubits=[0])  # circuit qubit 0 has no rule of its own
            self.assertEqual(s.probability(3), 0.0, method)
            self.assertEqual(s.probability(0), 1.0, method)

    def test_bad_qubit_maps_raise_and_change_nothing(self):
        bell = qcore.Circuit(2, 2)
        bell.h(0)
        bell.cx(0, 1)
        bell.measure_all()
        for method in self.METHODS:
            s, fresh = (qcore.Session(4, seed=2, method=method) for _ in range(2))
            for qubits, message in (([1], "lists 1"), ([0, 1, 2], "lists 3"),
                                    ([2, 2], "twice"), ([0, 4], "out of range")):
                with self.assertRaisesRegex(ValueError, message):
                    s.apply(bell, qubits=qubits)
            with self.assertRaises(OverflowError):
                s.apply(bell, qubits=[-1, 0])
            for _ in range(10):
                self.assertEqual(s.apply(bell, qubits=[3, 1]), fresh.apply(bell, qubits=[3, 1]))


class ConditionalTests(unittest.TestCase):
    """`Circuit.if_else` and `outcome_average` (M11, docs/dynamic-circuits.md)."""

    @staticmethod
    def teleport(a=1.1, b=0.7):
        c = qcore.Circuit(3, 3)
        c.ry(a, 0)
        c.rz(b, 0)
        c.h(1)
        c.cx(1, 2)
        c.cx(0, 1)
        c.h(0)
        c.measure(0, 0)
        c.measure(1, 1)
        fix_x = qcore.Circuit(3, 3)
        fix_x.x(2)
        fix_z = qcore.Circuit(3, 3)
        fix_z.z(2)
        c.if_else((1, True), fix_x)
        c.if_else((0, 1), fix_z)
        c.rz(-b, 2)
        c.ry(-a, 2)
        c.measure(2, 2)
        return c

    def test_teleportation_on_every_method(self):
        c = self.teleport()
        for method in ["statevector", "mps", "density_matrix"]:
            counts = qcore.run(c, 400, seed=3, method=method)
            self.assertEqual(sum(counts.values()), 400)
            self.assertTrue(all(k[0] == "0" for k in counts), (method, counts))
            self.assertEqual(len(counts), 4, method)
        rho, probabilities, dropped = qcore.outcome_average(c)
        self.assertEqual(dropped, 0.0)
        self.assertEqual(sorted(probabilities), ["000", "001", "010", "011"])
        for p in probabilities.values():
            self.assertAlmostEqual(p, 0.25, delta=1e-14)
        self.assertEqual(rho.shape, (8, 8))
        self.assertAlmostEqual(np.trace(rho).real, 1.0, delta=1e-14)

    def test_condition_forms_and_else(self):
        # q0 = 1 measured into c0; c1 never written reads 0.
        c = qcore.Circuit(2, 3)
        c.x(0)
        c.measure(0, 0)
        flip = qcore.Circuit(2, 3)
        flip.x(1)
        keep = qcore.Circuit(2, 3)
        c.if_else(([0, 1], 0b01), flip, keep)  # c1 c0 == 01: taken
        c.if_else((1, False), flip)  # c1 == 0: taken, flips back
        c.if_else(([1, 0], 0b01), keep, flip)  # c0 c1 == 01 is false: else flips again
        c.measure(1, 2)
        self.assertEqual(qcore.run(c, 20), {"101": 20})
        self.assertEqual(len(c), 6)

    def test_bodies_share_parameters(self):
        c = qcore.Circuit(1, 1)
        body = qcore.Circuit(1, 1)
        body.rx(qcore.Param(1), 0)
        c.if_else((0, False), body)
        self.assertEqual(c.num_params, 2)
        bound = c.bind([0.0, math.pi])
        bound.measure(0, 0)
        self.assertEqual(qcore.run(bound, 10), {"1": 10})

    def test_bad_conditions_and_bodies(self):
        c = qcore.Circuit(2, 2)
        body = qcore.Circuit(2, 2)
        for condition in [(0, 2), (0,), "c0", (0, -1), ([0, 0], 1), ([0, 1], 4), (5, True)]:
            with self.assertRaises(ValueError, msg=repr(condition)):
                c.if_else(condition, body)
        with self.assertRaises(ValueError):
            c.if_else((0, True), qcore.Circuit(3, 2))
        with self.assertRaises(ValueError):
            c.if_else((0, True), body, qcore.Circuit(2, 1))
        self.assertEqual(len(c), 0)

    def test_conditions_read_the_misread_bit(self):
        noise = qcore.NoiseModel()
        noise.add_readout(1.0, 0.0, qubits=[0])
        c = qcore.Circuit(2, 2)
        c.measure(0, 0)
        flip = qcore.Circuit(2, 2)
        flip.x(1)
        c.if_else((0, True), flip)
        c.measure(1, 1)
        for method in ["statevector", "density_matrix", "mps", "stabilizer"]:
            self.assertEqual(qcore.run(c, 30, noise=noise, method=method), {"11": 30}, method)
        _, probabilities, dropped = qcore.outcome_average(c, noise)
        self.assertEqual(dropped, 0.0)
        self.assertEqual(probabilities, {"11": 1.0})

    def test_outcome_average_without_measurements_is_the_density_matrix(self):
        c = qcore.Circuit(2)
        c.h(0)
        c.cx(0, 1)
        c.ry(0.3, 1)
        noise = qcore.NoiseModel()
        noise.add_depolarizing(0.05, num_qubits=2)
        rho, probabilities, dropped = qcore.outcome_average(c, noise)
        self.assertEqual(dropped, 0.0)
        np.testing.assert_allclose(rho, qcore.density_matrix(c, noise), atol=1e-12)
        self.assertEqual(probabilities, {"": 1.0})

    def test_outcome_average_path_limit(self):
        c = qcore.Circuit(4, 4)
        for q in range(4):
            c.h(q)
        c.measure_all()
        with self.assertRaises(ValueError):
            qcore.outcome_average(c, max_branches=15)
        _, probabilities, dropped = qcore.outcome_average(c, max_branches=16)
        self.assertEqual(dropped, 0.0)
        self.assertEqual(len(probabilities), 16)

    def test_session_and_qasm_round_trip(self):
        c = self.teleport()
        s = qcore.Session(3, seed=4)
        bits = s.apply(c)
        self.assertFalse(bits[2])
        text = c.to_qasm3()
        self.assertIn("if (c[1]) {", text)
        self.assertEqual(qcore.from_qasm3(text).to_qasm3(), text)


class ControlFlowTests(unittest.TestCase):
    """`while_loop`, `for_loop`, `switch`, `break_loop`, `continue_loop` and `outcome_average` dropped mass (M12)."""

    @staticmethod
    def rus_while():
        """Repeat-until-success: measure H|0>, retry while the bit reads 1."""
        c = qcore.Circuit(1, 1)
        c.h(0)
        c.measure(0, 0)
        body = qcore.Circuit(1, 1)
        body.reset(0)
        body.h(0)
        body.measure(0, 0)
        c.while_loop((0, True), body)
        return c

    def test_rus_while_ends_with_condition_false(self):
        c = self.rus_while()
        for method in ["statevector", "stabilizer", "mps", "density_matrix"]:
            counts = qcore.run(c, 200, seed=5, method=method)
            self.assertEqual(counts, {"0": 200}, method)

    def test_outcome_average_rus_while_reports_dropped(self):
        c = self.rus_while()
        rho, probabilities, dropped = qcore.outcome_average(c)
        self.assertGreater(dropped, 0.0)
        self.assertEqual(list(probabilities), ["0"])
        self.assertAlmostEqual(sum(probabilities.values()) + dropped, 1.0, delta=1e-12)
        self.assertAlmostEqual(np.trace(rho).real + dropped, 1.0, delta=1e-12)

    def test_for_loop_range_and_tuple(self):
        for loop_range in [range(3), (0, 6, 2), (6, 0, -2)]:
            c = qcore.Circuit(1, 1)
            body = qcore.Circuit(1, 1)
            body.rx(math.pi / 3, 0)
            c.for_loop(loop_range, body)
            c.measure(0, 0)
            self.assertEqual(qcore.run(c, 50, seed=1), {"1": 50}, repr(loop_range))

        # Empty range runs zero times.
        empty = qcore.Circuit(1, 1)
        flip = qcore.Circuit(1, 1)
        flip.x(0)
        empty.for_loop((3, 0, 1), flip)
        empty.measure(0, 0)
        self.assertEqual(qcore.run(empty, 20), {"0": 20})

    def test_switch_cases_and_default(self):
        # Register [0, 1] encodes values 0..3; case [0, 2] flips q2, case [1] flips q3, default flips both.
        def build(val, with_default=True):
            c = qcore.Circuit(4, 4)
            if val & 1:
                c.x(0)
            if val & 2:
                c.x(1)
            c.measure(0, 0)
            c.measure(1, 1)
            b_even = qcore.Circuit(4, 4)
            b_even.x(2)
            b_one = qcore.Circuit(4, 4)
            b_one.x(3)
            b_default = qcore.Circuit(4, 4)
            b_default.x(2)
            b_default.x(3)
            c.switch([0, 1], [([0, 2], b_even), ([1], b_one)], b_default if with_default else None)
            c.measure(2, 2)
            c.measure(3, 3)
            return c

        self.assertEqual(qcore.run(build(0), 10), {"0100": 10})
        self.assertEqual(qcore.run(build(2), 10), {"0110": 10})
        self.assertEqual(qcore.run(build(1), 10), {"1001": 10})
        self.assertEqual(qcore.run(build(3), 10), {"1111": 10})
        self.assertEqual(qcore.run(build(3, with_default=False), 10), {"0011": 10})

    def test_break_and_continue_with_loop_body(self):
        self.assertFalse(qcore.Circuit(2, 2).is_loop_body)
        self.assertTrue(qcore.Circuit.loop_body(2, 2).is_loop_body)

        # break_loop leaves a 2-iteration for_loop after 1 flip, leaving q0 in |1>.
        c_break = qcore.Circuit(1, 1)
        b_break = qcore.Circuit.loop_body(1, 1)
        b_break.x(0)
        b_break.break_loop()
        c_break.for_loop(range(2), b_break)
        c_break.measure(0, 0)
        self.assertEqual(qcore.run(c_break, 20), {"1": 20})

        # continue_loop skips the trailing x(0) while still flipping q1 three times.
        c_cont = qcore.Circuit(2, 2)
        b_cont = qcore.Circuit.loop_body(2, 2)
        b_cont.x(1)
        b_cont.continue_loop()
        b_cont.x(0)
        c_cont.for_loop(range(3), b_cont)
        c_cont.measure_all()
        self.assertEqual(qcore.run(c_cont, 20), {"10": 20})

        # Normal circuits reject break_loop / continue_loop.
        plain = qcore.Circuit(1, 1)
        with self.assertRaises(ValueError):
            plain.break_loop()
        with self.assertRaises(ValueError):
            plain.continue_loop()

        # Running a standalone loop_body with a top-level jump fails with ValueError.
        with self.assertRaises(ValueError):
            qcore.run(b_break, 1)
        with self.assertRaises(ValueError):
            qcore.run(b_cont, 1)

    def test_outcome_average_dropped_is_zero_without_while(self):
        c = qcore.Circuit(2, 2)
        c.h(0)
        c.measure(0, 0)
        body = qcore.Circuit(2, 2)
        body.x(1)
        c.for_loop(range(3), body)
        c.switch([0], [([1], body)])
        c.measure(1, 1)
        _, probabilities, dropped = qcore.outcome_average(c)
        self.assertEqual(dropped, 0.0)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, delta=1e-14)

    def test_bad_control_flow_arguments(self):
        c = qcore.Circuit(2, 2)
        ok = qcore.Circuit(2, 2)
        wrong_q = qcore.Circuit(3, 2)
        wrong_c = qcore.Circuit(2, 1)

        with self.assertRaises(ValueError):
            c.while_loop((0, True), wrong_q)
        with self.assertRaises(ValueError):
            c.while_loop((0, True), wrong_c)
        with self.assertRaises(ValueError):
            c.for_loop(range(2), wrong_q)
        with self.assertRaises(ValueError):
            c.for_loop(range(2), wrong_c)
        with self.assertRaises(ValueError):
            c.for_loop((0, 5, 0), ok)
        with self.assertRaises(ValueError):
            c.for_loop((0, 5), ok)
        with self.assertRaises(ValueError):
            c.for_loop("not-a-range", ok)
        with self.assertRaises(ValueError):
            c.switch([0], [([0], wrong_q)])
        with self.assertRaises(ValueError):
            c.switch([0], [([0], ok)], wrong_c)
        with self.assertRaises(ValueError):
            c.switch([0], [([0], ok), ([0], ok)])
        with self.assertRaises(ValueError):
            c.switch([0], [([2], ok)])
        with self.assertRaises(ValueError):
            c.switch([], [([0], ok)])
        self.assertEqual(len(c), 0)


class StubTests(unittest.TestCase):
    """`qcore/__init__.pyi` names every runtime class, function, method and parameter, and no more."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(STUB.read_text(encoding="utf-8"))

    def test_installed_package_ships_stubs(self):
        # A wheel built from the sdist once lost both files (#60).
        installed = Path(qcore.__file__).resolve().parent
        self.assertEqual((installed / "__init__.pyi").read_text(encoding="utf-8"),
                         STUB.read_text(encoding="utf-8"))
        self.assertTrue((installed / "py.typed").is_file())

    def test_module_names_match(self):
        stub = {n.name for n in self.tree.body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and not n.name.startswith("_")}
        self.assertEqual(stub, set(qcore.__all__))

    def test_functions_match(self):
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                self.assertEqual(stub_signature(node), runtime_signature(getattr(qcore, node.name)), node.name)

    def test_classes_match(self):
        for node in self.tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            cls = getattr(qcore, node.name)
            defs = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
            runtime = {k for k in vars(cls) if not k.startswith("__")}
            self.assertEqual({k for k in defs if not k.startswith("__")}, runtime, node.name)
            dunders = {k for k in defs if k.startswith("__")}
            self.assertLessEqual(dunders, set(vars(cls)) | {"__new__"}, node.name)
            if "__new__" in defs:
                self.assertEqual(stub_signature(defs["__new__"]), runtime_signature(cls), node.name)
            else:  # a result type the module returns and nobody builds
                with self.assertRaises(TypeError, msg=node.name):
                    cls()
            for name, fn in defs.items():
                is_property = any(isinstance(d, ast.Name) and d.id == "property" for d in fn.decorator_list)
                self.assertEqual(is_property, isinstance(vars(cls).get(name), property)
                                 or type(vars(cls).get(name)).__name__ == "getset_descriptor",
                                 f"{node.name}.{name}")
                if name.startswith("__") or is_property:
                    continue
                self.assertEqual(stub_signature(fn), runtime_signature(getattr(cls, name)),
                                 f"{node.name}.{name}")


def normalise_doc(doc):
    """Collapses every whitespace run (line wrapping, indentation) to one space; nothing else."""
    return " ".join(doc.split()) if doc else None


class DocstringTests(unittest.TestCase):
    """The runtime `__doc__` (`help()`, from `src/lib.rs`) equals the stub docstring (IDEs).

    Every public class, function, method and property needs a docstring on both sides.
    The texts must agree word for word once whitespace is normalised.
    """

    @classmethod
    def setUpClass(cls):
        tree = ast.parse(STUB.read_text(encoding="utf-8"))
        cls.pairs = []  # (name, stub docstring, runtime docstring)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                cls.pairs.append((node.name, ast.get_docstring(node),
                                  getattr(qcore, node.name).__doc__))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                runtime_cls = getattr(qcore, node.name)
                cls.pairs.append((node.name, ast.get_docstring(node), runtime_cls.__doc__))
                for fn in node.body:
                    if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("_"):
                        cls.pairs.append((f"{node.name}.{fn.name}", ast.get_docstring(fn),
                                          getattr(runtime_cls, fn.name).__doc__))

    def test_every_public_item_is_covered(self):
        names = {n for n, _, _ in self.pairs}
        for public in qcore.__all__:
            self.assertIn(public, names)
        self.assertGreater(len(self.pairs), len(qcore.__all__))

    def test_docstrings_exist_on_both_sides(self):
        for name, stub_doc, runtime_doc in self.pairs:
            self.assertTrue(stub_doc and stub_doc.strip(), f"{name}: no docstring in the stub")
            self.assertTrue(runtime_doc and runtime_doc.strip(), f"{name}: no runtime docstring")

    def test_docstrings_match(self):
        for name, stub_doc, runtime_doc in self.pairs:
            with self.subTest(name):
                self.assertEqual(normalise_doc(runtime_doc), normalise_doc(stub_doc))


class StubDocstringSyncTests(unittest.TestCase):
    """The stub's public docstrings are exactly what `tools/sync_stub_docs.py` writes from the runtime."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("sync_stub_docs", SYNC_STUB_DOCS)
        cls.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tool)

    def test_stub_is_not_stale(self):
        current = STUB.read_text(encoding="utf-8")
        self.assertEqual(self.tool.render(current, qcore), current,
                         "stale stub docstrings: run tools/sync_stub_docs.py")

    def test_edited_stub_docstring_is_detected_and_repaired(self):
        current = STUB.read_text(encoding="utf-8")
        needle = "A circuit parameter"
        self.assertIn(needle, current)
        stale = current.replace(needle, "A circuit parameters", 1)
        self.assertNotEqual(self.tool.render(stale, qcore), stale)
        self.assertEqual(self.tool.render(stale, qcore), current)


class QaoaTests(unittest.TestCase):
    def check_against_aer(self, n, edges, reps, params):
        circuit = qcore.qaoa_maxcut(n, edges, reps)
        self.assertEqual(circuit.num_params, 2 * reps)
        bound = circuit.bind(params)
        ours = qcore.statevector(bound)
        theirs = aer_qaoa_state(n, edges, reps, params)
        self.assertLess(distance_up_to_global_phase(ours, theirs), TOLERANCE)

        terms = qcore.maxcut_observable(n, edges)
        cut_ours = qcore.expectation(bound, terms)
        cut_theirs = Statevector(theirs).expectation_value(SparsePauliOp.from_list(terms)).real
        self.assertAlmostEqual(cut_ours, cut_theirs, places=10)

    def test_ring4_p1_matches_aer(self):
        self.check_against_aer(4, RING4, 1, [0.6, 0.35])

    def test_weighted5_p2_matches_aer(self):
        edges = [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 2.0), (3, 4, 1.5), (4, 0, 0.7), (0, 2, 1.2)]
        self.check_against_aer(5, edges, 2, [0.4, 0.9, 0.3, 0.15])

    def test_variational_loop_reaches_the_p1_optimum(self):
        # A Python-side grid search over (γ, β): the loop a variational optimizer would run.
        circuit = qcore.qaoa_maxcut(4, RING4, 1)
        terms = qcore.maxcut_observable(4, RING4)
        best = max(
            qcore.expectation(circuit.bind([g, b]), terms)
            for g in np.linspace(0, math.pi, 31)
            for b in np.linspace(0, math.pi / 2, 31)
        )
        # p = 1 QAOA on a ring cuts 3/4 of the edges at best.
        self.assertGreater(best, 2.95)
        self.assertLessEqual(best, 3.0 + 1e-9)


QCORE_BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
               "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]


class QasmTests(unittest.TestCase):
    def test_qiskit_exports_run_on_qcore(self):
        sim = AerSimulator(method="statevector")
        for seed in range(5):
            qc = transpile(random_circuit(5, 10, max_operands=3, seed=100 + seed),
                           basis_gates=QCORE_BASIS, optimization_level=0)
            ours = qcore.statevector(qcore.from_qasm3(qasm3.dumps(qc)))
            ref = qc.copy()
            ref.save_statevector()
            theirs = np.asarray(sim.run(ref).result().get_statevector())
            self.assertLess(distance_up_to_global_phase(ours, theirs), TOLERANCE, f"seed {seed}")

    def test_round_trip_and_errors(self):
        c = qcore.Circuit(2, 2)
        c.h(0)
        c.cp(0.25, 0, 1)
        c.measure_all()
        text = c.to_qasm3()
        self.assertIn("cp(0.25) q[0], q[1];", text)
        self.assertEqual(qcore.from_qasm3(text).to_qasm3(), text)
        with self.assertRaisesRegex(ValueError, "line 2, column 1: unknown gate"):
            qcore.from_qasm3("qubit[1] q;\nu4(0, pi) q[0];")


if __name__ == "__main__":
    unittest.main()
