"""Quantum natural gradient from shots on the VQE problem of vqe.py.

Runs method="qng" over qcore.shot_cost with the full metric (fidelity parameter-shift)
and with its block-diagonal approximation (one circuit per layer), plus a standalone
shot estimate of the block-diagonal metric via qcore.metric_tensor.
"""

import math

import numpy as np

import qcore

terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
start = [0.5, -0.5, 0.5, -0.5]
shots = 1000


def gap(x):
    """The exact energy at x above the ground energy -sqrt(2)."""
    return qcore.expectation(ansatz.bind(list(x)), terms) + math.sqrt(2)


exact_block = qcore.metric_tensor(ansatz, start, approx="block")
sampled_block = qcore.metric_tensor(ansatz, start, approx="block", shots=shots, seed=7)
max_diff = float(np.max(np.abs(sampled_block - exact_block)))
print(f"block metric ({shots} shots): max |sampled - exact| = {max_diff:.4f}")

for name, metric in (("QNG full: ", "full"), ("QNG block:", "block")):
    cost = qcore.shot_cost(ansatz, terms, shots, seed=7)
    result = qcore.minimize(
        cost,
        start,
        method="qng",
        pass_request=True,
        metric=metric,
        absolute_metric=True,
        regularization=1e-2,
        learning_rate=0.1,
        max_iterations=60,
        gradient_tolerance=0.0,
    )
    print(f"{name} E - E0 = {gap(result.x):.4f}, {result.shots} shots run")
