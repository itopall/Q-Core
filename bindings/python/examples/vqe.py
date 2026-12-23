"""A small VQE: L-BFGS on exact (adjoint) gradients; damped Newton, Newton-CG and
trust-region Newton-CG on the exact Hessian; L-BFGS-B with box bounds; COBYLA with an
entanglement constraint and box bounds; then SPSA on shot-based energies, plain and
with gain calibration and resampling."""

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

# `qcore.hessian` returns (value, gradient, hessian), the triple Newton wants.
newton = qcore.minimize(lambda x: qcore.hessian(ansatz, hamiltonian, x), start, method="newton")
print(f"Newton energy after {newton.iterations} iterations: {newton.value:.9f}")

# The same triple feeds SciPy's Newton-CG and trust-ncg, which use the Hessian only in
# products with a vector.
for method, name in [("newton_cg", "Newton-CG"), ("trust_ncg", "trust-region Newton-CG")]:
    run = qcore.minimize(lambda x: qcore.hessian(ansatz, hamiltonian, x), start, method=method)
    print(f"{name} energy after {run.iterations} iterations: {run.value:.9f}")

# L-BFGS-B keeps every angle it evaluates in [-pi, pi].
bounded = qcore.minimize(
    lambda x: qcore.gradient(ansatz, hamiltonian, x), start, method="lbfgs_b",
    bounds=[(-math.pi, math.pi)] * 4,
)
print(f"L-BFGS-B energy in [-π, π] after {bounded.iterations} iterations: {bounded.value:.9f}")

# COBYLA keeps the entanglement down: the concurrence |sin(x0) * cos(x1)| of the ansatz's
# state is at most 1/2, which raises the minimum to -1.375. The constraint and the bounds
# hold at the end; during the run COBYLA may evaluate the energy outside them.
constrained = qcore.minimize(
    lambda x: qcore.expectation(ansatz.bind(x), hamiltonian),
    start,
    method="cobyla",
    initial_radius=0.5,
    bounds=[(-math.pi, math.pi)] * 4,
    constraints=[{"type": "ineq", "fun": lambda x: 0.25 - (math.sin(x[0]) * math.cos(x[1])) ** 2}],
)
print(f"COBYLA energy with concurrence at most 1/2: {constrained.value:.6f}")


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


# Calibration picks `a` from 10 perturbations at the start (first step about 0.3 per
# parameter) and `resamplings=2` averages two perturbations per step: half the
# iterations for about the same number of evaluations, and no `a` tuned by hand.
calls = 0
calibrated = qcore.minimize(
    energy, start, method="spsa", max_iterations=150, seed=5, resamplings=2,
    calibration_steps=10, target_magnitude=0.3, calibration_seed=3,
)
exact, _ = qcore.gradient(ansatz, hamiltonian, list(calibrated.x))
print(
    f"calibrated SPSA, 2 resamplings: {calibrated.value:.4f} ± {std_error:.4f}; "
    f"exact at its parameters: {exact:.4f}"
)
