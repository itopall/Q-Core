"""Factor 15 with Shor's algorithm; the retry loop over bases lives here."""

import math

import qcore

n = 15
m = qcore.default_evaluation_qubits(n)  # 8 evaluation qubits, 12 in all
factors = None

for attempt, a in enumerate([5, 14, 7, 2], start=1):
    if math.gcd(a, n) != 1:
        print(f"a={a}: shares a factor with n, skip")
        continue
    circuit = qcore.order_finding(a, n, m)
    for j in range(m):
        circuit.measure(j, j)  # read the evaluation register
    # One shot per attempt; the seed changes with the attempt, so the run is repeatable.
    outcome = int(next(iter(qcore.run(circuit, 1, seed=attempt))), 2)
    r = qcore.order_from_bits(outcome, m, a, n)
    factors = None if r is None else qcore.factors_from_order(a, r, n)
    print(f"a={a}: measured {outcome}, order {r}, factors {factors}")
    if factors is not None:
        break

print(f"{n} = {factors[0]} * {factors[1]}")

try:
    qcore.order_finding(5, n, m)  # 5 shares a factor with 15
except ValueError as err:
    print("ValueError:", err)
