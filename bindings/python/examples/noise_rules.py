"""Errors on named gates and qubits, Kraus channels, and errors on measure, reset and delay."""

import numpy as np
import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)  # every one-qubit gate, every qubit
noise.add_depolarizing(0.05, gates=["h"], qubits=[0])  # h on qubit 0: replaces the above there
noise.add_thermal_relaxation(50.0, 30.0, 0.1, gates=["rx", "ry"])  # T1, T2, gate time (any one unit)
k0 = np.eye(4, dtype=complex)
k0[3, 3] = np.sqrt(0.9)
k1 = np.zeros((4, 4), dtype=complex)
k1[0, 3] = np.sqrt(0.1)  # |11> -> |00>, index x0 + 2*x1 as in Qiskit
noise.add_kraus([k0, k1], gates=["cx"])
noise.add_pauli([("X", 0.02)], gates=["reset"])  # a bad reset, sometimes left in |1>
noise.add_thermal_relaxation(50.0, 30.0, 1.0, gates=["measure"])  # acts before measuring
noise.add_readout(0.1, 0.1, qubits=[1])  # qubit 1's readout only

# Idle noise: relaxation over every delay's duration (T1, T2 in seconds).
noise.add_delay_relaxation(50e-6, 30e-6)

c = qcore.Circuit(2, 2)
c.x(0)
c.delay(20.0, 0, unit="us")  # qubit 0 waits 20 microseconds in |1>
c.measure(0, 0)
c.reset(1)
c.measure(1, 1)
counts = qcore.run(c, 10_000, seed=5, noise=noise)
print(dict(sorted(counts.items())))
print(f"P(qubit 0 decayed) ~ {sum(k for b, k in counts.items() if b[-1] == '0') / 10_000:.3f}")
