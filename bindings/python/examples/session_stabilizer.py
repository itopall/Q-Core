"""A 1000-player agreement game on a stabilizer session: Clifford gates only."""

import numpy as np
import qcore

n = 1000
s = qcore.Session(n, seed=3, method="stabilizer")

ghz = qcore.Circuit(n)
ghz.h(0)
for q in range(1, n):
    ghz.cx(q - 1, q)
s.apply(ghz)

# Peeks are exact and never collapse the state, at any size.
ends = ("ZZ", [0, n - 1], 1.0)  # sparse term: Z on the first and last player
print("<Z_0 Z_999> =", s.expectation([ends]))
print("<X...X>     =", s.expectation([("X" * n, 1.0)]))
print("P(player 500 reads 1) =", s.probability(500))

# Every player reads the same bit.
first = s.measure(0)
print("all agree:", all(s.measure(q) == first for q in range(0, n, 37)))

# Up to 30 qubits, the full vector: a tableau has no global phase, so the
# first nonzero amplitude is made real and positive.
small = qcore.Session(2, seed=0, method="stabilizer")
bell = qcore.Circuit(2)
bell.h(0)
bell.cx(0, 1)
bell.s(1)
small.apply(bell)
print("amplitudes:", np.round(small.statevector(), 3).tolist())

# Non-Clifford gates are refused and the session is left as it was.
t = qcore.Circuit(2)
t.t(0)
try:
    small.apply(t)
except ValueError as err:
    print("ValueError:", err)
