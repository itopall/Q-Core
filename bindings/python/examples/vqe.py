"""A small VQE: L-BFGS on exact (adjoint) gradients, then SPSA on shot-based energies."""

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

start = [0.5, -0.5, 0.5, -0.5]

# `qcore.gradient` returns (value, gradient), the pair L-BFGS wants.
result = qcore.minimize(lambda x: qcore.gradient(ansatz, hamiltonian, x), start, method="lbfgs")
print(f"L-BFGS energy after {result.iterations} iterations: {result.value:.9f}")
print(f"exact ground energy: {-math.sqrt(2):.9f}")


# SPSA needs only values, so it can run on shot-based estimates (seed 1000 + call).
calls = 0
std_error = float("nan")


def energy(x):
    global calls, std_error
    calls += 1
    estimate = qcore.estimate(ansatz.bind(x), hamiltonian, shots=4000, seed=1000 + calls)
    std_error = estimate["std_error"]
    return estimate["value"]


noisy = qcore.minimize(energy, start, method="spsa", a=0.6, max_iterations=300, seed=5)
exact, _ = qcore.gradient(ansatz, hamiltonian, list(noisy.x))
print(
    f"SPSA energy estimate (4000 shots): {noisy.value:.4f} ± {std_error:.4f}; "
    f"exact at its parameters: {exact:.4f}"
)
