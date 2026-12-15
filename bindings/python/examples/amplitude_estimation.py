"""Estimate the probability of a good outcome two ways: phase estimation and MLAE."""

import math

import qcore

# State preparation A: one qubit rotated so the good state |1> has amplitude a = 0.3.
a = 0.3
state_prep = qcore.Circuit(1)
state_prep.ry(2 * math.asin(math.sqrt(a)), 0)
oracle = qcore.good_state_oracle(1, [1])  # flips the sign of |1>

# Canonical amplitude estimation: phase estimation of the Grover operator.
m = 6
circuit = qcore.amplitude_estimation(m, state_prep, oracle)
for j in range(m):
    circuit.measure(j, j)  # read the evaluation register
counts = qcore.run(circuit, 2000, seed=7)
best = max(counts, key=lambda k: counts[k])
print("most likely outcome:", best, "->", round(qcore.amplitude_from_bits(int(best, 2), m), 4))

# Maximum-likelihood estimation: no evaluation register, just counts at powers 0, 1, 2, 4.
data = []
for k in (0, 1, 2, 4):
    run_k = qcore.grover_power(state_prep, oracle, k)
    run_k.measure_all()
    shots = 200
    hits = qcore.run(run_k, shots, seed=100 + k).get("1", 0)
    data.append((k, shots, hits))
estimate = qcore.mlae(data)
print("mlae amplitude:", round(estimate.amplitude, 4), "+-", round(estimate.std_error, 4))
print("exact amplitude:", a)

try:
    qcore.mlae([])
except ValueError as err:
    print("ValueError:", err)
