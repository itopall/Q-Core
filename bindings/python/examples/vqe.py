"""A small VQE: minimize a 2-qubit Hamiltonian with exact (adjoint) gradients."""

import math

import qcore

# H = ZZ + 0.5 (XI + IX); its ground energy is -sqrt(2).
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]

# Ry layer, CX, Ry layer: real amplitudes, 4 parameters.
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)

values = [0.5, -0.5, 0.5, -0.5]
learning_rate = 0.2
for _ in range(300):
    _, grad = qcore.gradient(ansatz, hamiltonian, values)
    values = [v - learning_rate * d for v, d in zip(values, grad)]

energy, _ = qcore.gradient(ansatz, hamiltonian, values)
print(f"energy after 300 steps: {energy:.9f}")
print(f"exact ground energy: {-math.sqrt(2):.9f}")
