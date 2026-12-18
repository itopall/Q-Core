"""Plain and natural-gradient descent on the VQE problem of vqe.py.

Both use the same step size; the natural gradient (method "qng") preconditions each step
with the metric tensor of the ansatz, (g + eps*I) x = grad E, and needs far fewer steps
to reach the ground energy of H = ZZ + 0.5 (XI + IX), which is -sqrt(2).
"""

import math

import qcore

STEP = 0.1
REGULARIZATION = 1e-3
TOLERANCE = 1e-6
MAX_STEPS = 2000
START = [0.5, -0.5, 0.5, -0.5]

ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ground = -math.sqrt(2)


def descend(natural):
    """Steps until E - E0 < TOLERANCE, and the energy reached, read from the history."""
    if natural:
        # `metric_evaluation` returns (value, gradient, metric), what "qng" wants.
        result = qcore.minimize(
            lambda x: qcore.metric_evaluation(ansatz, hamiltonian, x), START, method="qng",
            learning_rate=STEP, regularization=REGULARIZATION, max_iterations=MAX_STEPS,
        )
    else:
        result = qcore.minimize(
            lambda x: qcore.gradient(ansatz, hamiltonian, x), START, method="gradient_descent",
            learning_rate=STEP, max_iterations=MAX_STEPS,
        )
    for steps, value, _ in result.history:
        if value - ground < TOLERANCE:
            return steps, value
    raise RuntimeError("no convergence")


plain, e_plain = descend(natural=False)
natural, e_natural = descend(natural=True)
print(f"ground energy  -√2 = {ground:.6f}")
print(f"plain gradient   {plain:4} steps, E = {e_plain:.6f}")
print(f"natural gradient {natural:4} steps, E = {e_natural:.6f}")
