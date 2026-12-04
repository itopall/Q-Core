"""Exact expectation values and the shot-based estimator, on QAOA MaxCut."""

import qcore

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]  # a 4-ring
ansatz = qcore.qaoa_maxcut(4, edges, reps=1)  # parameters: [gamma0, beta0]
cut = qcore.maxcut_observable(4, edges)  # [(label, coeff), ...]
print(cut[:2])

circuit = ansatz.bind([0.6, 0.35])
exact = qcore.expectation(circuit, cut)
print(f"exact:    {exact:.6f}")

e = qcore.estimate(circuit, cut, shots=4000, seed=1)
print(f"estimate: {e['value']:.4f} +/- {e['std_error']:.4f} ({e['groups']} group, {e['shots']} shots)")
print("within 3 standard errors:", abs(e["value"] - exact) < 3 * e["std_error"])
