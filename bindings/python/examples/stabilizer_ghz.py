"""A 1000-qubit GHZ state on the stabilizer backend."""

import qcore

n = 1000
ghz = qcore.Circuit(n, n)
ghz.h(0)
for q in range(1, n):
    ghz.cx(q - 1, q)
ghz.measure_all()

counts = qcore.run(ghz, 10, seed=1, method="stabilizer")
for bits, k in sorted(counts.items()):
    print(bits[:8] + "..." + bits[-8:], k)  # all 0s or all 1s

not_clifford = qcore.Circuit(2)
not_clifford.t(0)  # not a Clifford gate
try:
    qcore.run(not_clifford, 1, method="stabilizer")
except ValueError as err:
    print("ValueError:", err)
