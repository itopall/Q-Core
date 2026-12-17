"""Plain and natural-gradient descent on the VQE problem of vqe.py.

Both use the same step size; the natural gradient preconditions each step with the
metric tensor of the ansatz, (g + eps*I) x = grad E, and needs far fewer steps to reach
the ground energy of H = ZZ + 0.5 (XI + IX), which is -sqrt(2).
"""

import math

import qcore

STEP = 0.1
REGULARIZATION = 1e-3
TOLERANCE = 1e-6

ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
hamiltonian = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ground = -math.sqrt(2)


def descend(natural):
    """Steps until E - E0 < TOLERANCE, and the energy reached."""
    x = [0.5, -0.5, 0.5, -0.5]
    for steps in range(2000):
        if natural:
            value, _, direction = qcore.natural_gradient(ansatz, hamiltonian, x, REGULARIZATION)
        else:
            value, direction = qcore.gradient(ansatz, hamiltonian, x)
        if value - ground < TOLERANCE:
            return steps, value
        x = [xi - STEP * d for xi, d in zip(x, direction)]
    raise RuntimeError("no convergence")


plain, e_plain = descend(natural=False)
natural, e_natural = descend(natural=True)
print(f"ground energy  -√2 = {ground:.6f}")
print(f"plain gradient   {plain:4} steps, E = {e_plain:.6f}")
print(f"natural gradient {natural:4} steps, E = {e_natural:.6f}")
