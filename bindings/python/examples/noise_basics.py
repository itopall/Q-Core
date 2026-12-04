"""Depolarizing gate errors and readout errors, sampled with quantum trajectories."""

import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)  # after every one-qubit gate
noise.add_depolarizing(0.03, num_qubits=2)  # after every two-qubit gate
noise.add_readout(0.02, 0.05)  # P(read 1 | 0), P(read 0 | 1) on every qubit

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()

ideal = qcore.run(bell, 10_000, seed=1)
noisy = qcore.run(bell, 10_000, seed=1, noise=noise)
print("ideal:", dict(sorted(ideal.items())))
print("noisy:", dict(sorted(noisy.items())))
print("same seed, same noisy counts:", noisy == qcore.run(bell, 10_000, seed=1, noise=noise))
