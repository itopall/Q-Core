"""A 200-qubit chain on the matrix-product-state backend, with its truncation report."""

import qcore

n = 200
c = qcore.Circuit(n, n)
for _ in range(3):  # three brick layers: entanglement grows, but slowly
    for q in range(n):
        c.ry(0.3, q)
    for q in range(n - 1):
        c.rzz(0.5, q, q + 1)
c.measure_all()

counts, report = qcore.run_mps(c, 100, seed=1, max_bond=4)
print("distinct bitstrings:", len(counts))
print("max bond:", report["max_bond"])
print("truncations:", report["truncations"])
print(f"discarded weight: {report['discarded_weight']:.1e}")
print(f"fidelity lower bound: {report['fidelity_lower_bound']:.6f}")

_, report = qcore.run_mps(c, 100, seed=1)  # default: no bond cap
print("without a cap, max bond:", report["max_bond"])
