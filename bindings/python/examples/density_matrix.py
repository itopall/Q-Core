"""Exact noisy results with the density-matrix method."""

import numpy as np
import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)
noise.add_depolarizing(0.03, num_qubits=2)

pair = qcore.Circuit(2)
pair.h(0)
pair.cx(0, 1)

rho = qcore.density_matrix(pair, noise=noise)  # (4, 4) complex128, no sampling error
print("shape:", rho.shape)
print("diagonal:", np.round(rho.diagonal().real, 4).tolist())
print(f"purity Tr(rho^2): {np.trace(rho @ rho).real:.4f}")

s = qcore.Session(2, seed=7, noise=noise, method="density_matrix")
s.apply(pair)
print(f"<ZZ> = {s.expectation([('ZZ', 1.0)]):.4f}")  # exact Tr(rho ZZ)

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
counts = qcore.run(bell, 10_000, seed=1, noise=noise, method="density_matrix")
print(dict(sorted(counts.items())))
