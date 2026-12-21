"""Shot-aware optimization on the VQE problem of vqe.py.

iCANS picks each parameter's gradient shots per iteration (method="icans" over
qcore.shot_cost), Rosalin is the same optimizer over term sampling
(allocation="sampled"), and QN-SPSA preconditions SPSA's step with a metric
estimated from fidelities (method="qnspsa").
"""

import math

import qcore

terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.ry(qcore.Param(1), 1)
ansatz.cx(0, 1)
ansatz.ry(qcore.Param(2), 0)
ansatz.ry(qcore.Param(3), 1)
start = [0.5, -0.5, 0.5, -0.5]


def gap(x):
    """The exact energy at x above the ground energy -sqrt(2)."""
    return qcore.expectation(ansatz.bind(list(x)), terms) + math.sqrt(2)


for name, allocation in (("iCANS:  ", "equal"), ("Rosalin:", "sampled")):
    cost = qcore.shot_cost(ansatz, terms, 100, seed=7, allocation=allocation)
    result = qcore.minimize(
        cost,
        start,
        method="icans",
        pass_request=True,
        learning_rate=0.5,
        lipschitz=2.0,  # sum of |c_k| bounds it for Pauli rotations
        min_shots=10,
        max_iterations=10_000,
        shot_budget=200_000,  # requested shots, final evaluation included
    )
    print(f"{name} E - E0 = {gap(result.x):.4f}, {result.shots} shots run")

result = qcore.minimize(
    lambda x: qcore.expectation(ansatz.bind(x), terms),
    start,
    method="qnspsa",
    fidelity=lambda x, y: qcore.fidelity(ansatz, x, y),
    a=0.5,
    max_iterations=300,
    seed=5,
)
print(f"QN-SPSA: E - E0 = {gap(result.x):.6f} (exact energy and fidelity)")
