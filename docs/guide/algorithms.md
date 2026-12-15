# Algorithms

`qcore` builds the circuits of three reference algorithms and reads their results; you
run the circuits with `run` like any other. All three are classical simulations: the
widths below are what the state-vector backend can hold, and nothing here is a
quantum speed-up. The design is in [docs/algorithms.md](../algorithms.md).

Every function raises `ValueError` for an invalid argument (a zero secret, a modulus
below 3, a base that shares a factor with the modulus, empty counts).

## Simon's algorithm

`simon(n, secret)` builds the circuit for a function `f` with `f(x) = f(x XOR secret)`:
inputs are qubits `0..n`, outputs `n..2n`, and the `n` classical bits are for the input
register. Measure the inputs; each shot is a string `y` with `y . secret = 0`. Collect
distinct non-zero outcomes as integers and give them to `simon_recover(n, samples)`,
which returns the secret once `n - 1` independent samples pin it down and `None`
before that.

<!-- example: bindings/python/examples/simon.py -->
```python
"""Simon's algorithm: find the hidden string of a two-to-one function."""

import qcore

n = 4
secret = 0b1011  # f(x) = f(x XOR secret); the algorithm never sees this number

circuit = qcore.simon(n, secret)  # inputs are qubits 0..n, outputs n..2n
for q in range(n):
    circuit.measure(q, q)  # read the input register only

# Each shot gives a string y with y . secret = 0 (mod 2). Keep the distinct non-zero
# ones until they pin the secret down.
samples = []
found = None
for seed in range(1, 20):
    outcome = int(next(iter(qcore.run(circuit, 1, seed=seed))), 2)
    if outcome != 0 and outcome not in samples:
        samples.append(outcome)
    found = qcore.simon_recover(n, samples)
    if found is not None:
        break

print("samples:", [format(s, f"0{n}b") for s in samples])
print("recovered:", format(found, f"0{n}b"), "expected:", format(secret, f"0{n}b"))

# Too few samples do not determine the secret.
print("after one sample:", qcore.simon_recover(n, samples[:1]))

try:
    qcore.simon(n, 0)  # a zero secret would make f one-to-one
except ValueError as err:
    print("ValueError:", err)
```

<!-- output: bindings/python/examples/simon.py -->
```text
samples: ['1001', '1101', '0100', '0011']
recovered: 1011 expected: 1011
after one sample: None
ValueError: Simon's secret must be non-zero
```

## Amplitude estimation

Give a state preparation `A` and a phase oracle that flips the sign of the good basis
states (`good_state_oracle(n, states)` builds one for a list of states). The good
outcome has probability `a = sin(theta)**2`, and `grover_operator(A, oracle)` rotates
by `2*theta`.

- `amplitude_estimation(m, A, oracle)` is phase estimation of that operator with `m`
  evaluation qubits (qubits `0..m`, measured into clbits `0..m`); decode an outcome
  with `amplitude_from_bits(bits, m)`.
- `grover_power(A, oracle, k)` is `A` followed by `k` Grover steps. Count the good
  outcomes at several `k` and give `(k, shots, hits)` triples to `mlae`, which returns
  an `AmplitudeEstimate` with `theta`, `amplitude` and `std_error`. It is a pure
  function of the counts, and the data should include `k = 0`.

<!-- example: bindings/python/examples/amplitude_estimation.py -->
```python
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
```

<!-- output: bindings/python/examples/amplitude_estimation.py -->
```text
most likely outcome: 001100 -> 0.3087
mlae amplitude: 0.2991 +- 0.003
exact amplitude: 0.3
ValueError: maximum-likelihood estimation needs counts
```

## Order finding and Shor's algorithm

`order_finding(a, n, m)` evaluates the order of `a` modulo `n` with `m` evaluation
qubits (qubits `0..m`) above a target register of `ceil(log2(n))` qubits.
`default_evaluation_qubits(n)` gives `2 * ceil(log2(n))`, enough for the continued
fraction step; the circuit then has 12 qubits for `n = 15` and 18 for `n = 35`.
`order_from_bits(bits, m, a, n)` turns one measurement into an order or `None`, and
`factors_from_order(a, r, n)` turns an order into the factors `(p, q)` or `None`
(an odd order, or `a**(r/2) = -1 mod n`). `modular_multiplier(c, n)` is the building
block: the permutation `y -> c*y mod n`.

One measurement can fail, so the retry loop is yours: try another base, with a seed
per attempt.

<!-- example: bindings/python/examples/shor.py -->
```python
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
```

<!-- output: bindings/python/examples/shor.py -->
```text
a=5: shares a factor with n, skip
a=14: measured 0, order None, factors None
a=7: measured 3, order 4, factors (3, 5)
15 = 3 * 5
ValueError: base 5 is not coprime to modulus 15
```
