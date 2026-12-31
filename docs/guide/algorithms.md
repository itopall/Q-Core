# Algorithms

`qcore` builds the circuits of three reference algorithms and reads their results; you
run the circuits with `run` like any other; a last section covers the Trotter circuits and
phase estimation they are built from. All of it is classical simulation: the
widths below are what the state-vector backend can hold, and nothing here is a
quantum speed-up. The design is in [docs/algorithms.md](../algorithms.md).

Every function raises `ValueError` for an invalid argument (a zero secret, a modulus
below 3, a base that shares a factor with the modulus, empty counts, an unsupported
Suzuki order).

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

`iterative_order_finding(a, n, m)` builds the same order finding with a single control
qubit, measured and reset after each bit: 7 qubits for `n = 35` instead of 18. Its
measurements are part of the circuit, so pass it to `run` as it is; `order_from_bits` reads
its outcomes as it reads those of `order_finding`
([Rust](rust.md#shors-algorithm-with-one-control-qubit) has an example).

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

## Trotter circuits and phase estimation

`trotter(terms, num_qubits, time, steps=1, order=1)` builds a circuit for the Trotter
approximation of `e^{-iHt}` with `H = sum_k c_k P_k`, taking the terms (dense
`(label, coeff)` or sparse `(letters, qubits, coeff)`, as in `expectation`) in the
order given. Each of the `steps` steps applies every term once, so the circuit is an
approximation whose error shrinks as the steps grow. `time` is a float or a `Param`,
so a gradient with respect to the time works. The `order` picks the product formula:

- `1` is Lie–Trotter: each step applies the terms once, in order.
- `2` is second-order Suzuki: half steps of every term but the last, the last term's
  full step, then the half steps in reverse order.
- An even `order` from `4` to `12` is Suzuki's recursion over the second-order step,
  which uses `5**(order/2 - 1)` second-order blocks per step (3125 at order 12). The
  circuit matches Qiskit's `SuzukiTrotter` rotation for rotation. An odd order, or one
  above 12, raises `ValueError`.

Identity terms only add a global phase, which a circuit does not hold, so `trotter`
leaves them out: the state equals Qiskit's `PauliEvolutionGate` times `e^{+i c_I t}`.
Zero steps raise `ValueError`.

Phase estimation reads the eigenphase `phi` of a unitary `U` on an eigenstate,
`U|psi> = e^{2 pi i phi}|psi>`, into `m` bits. The functions return circuits with the
`m` evaluation qubits first (`0..m`), the target register after them, `m` classical
bits (clbit `j` for evaluation qubit `j`) and no measurement; the target starts in
`|0...0>`. Measure the evaluation qubits, then decode an outcome with
`phase_from_bits(bits, m)`, which returns `k / 2**m`. The bit order is Qiskit's, so
count keys equal Qiskit's.

- `phase_estimation(m, unitary)` repeats the controlled `unitary` `2**j` times for
  evaluation qubit `j`: `2**m - 1` controlled copies in all.
- `phase_estimation_powers(m, powers)` takes the circuits `powers[j] = U**(2**j)`
  from you and applies each once. For a Trotter evolution that is the same evolution
  over `2**j * t`, which is cheaper than repeating one step.
- `iterative_phase_estimation(m, powers)` reads the same bits one at a time through a
  single ancilla (qubit 0, the target after it): each of the `m` rounds applies a
  Hadamard, the controlled `powers[j]` and phase corrections conditioned on the bits
  already read, measures the ancilla into its clbit and resets it. The circuit is
  `1 + width` qubits instead of `m + width`, it measures itself, and its count keys
  and probabilities match `phase_estimation` key for key. It is a dynamic circuit, so
  it runs on the state-vector, density-matrix and trajectory backends.
  `iterative_phase_estimation_from(m, prep, powers)` first applies the circuit `prep`
  to the target register, to estimate the phase of a state other than `|0...0>`.

A circuit given to these functions must be controllable: it cannot hold a
measurement, a reset or control flow. Parametric angles stay parametric.

The example measures the error of each order against the exact evolution, then reads
the phase `5/8` of a diagonal evolution all three ways.

<!-- example: bindings/python/examples/trotter_phase.py -->
```python
"""Trotter circuits for e^{-iHt}, and phase estimation of an evolution built from them."""

import numpy as np

import qcore

# H = ZZ + 0.5 (XI + IX) on two qubits: the terms do not commute, so a product formula
# has an error. Dense labels put the highest qubit first, as in Qiskit.
terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
time = 1.0

# The exact e^{-iHt} from a dense matrix (little-endian: the first label letter is the
# highest qubit, which is `np.kron` order).
x, z, eye = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)
h = np.kron(z, z) + 0.5 * np.kron(x, eye) + 0.5 * np.kron(eye, x)
values, vectors = np.linalg.eigh(h)
exact = (vectors * np.exp(-1j * time * values)) @ vectors.conj().T[:, 0]

# Error 1 - |<exact|trotter>|^2 from |00>, per order, at 4 steps. Order 1 is Lie-Trotter,
# 2 is second-order Suzuki, and 4 and above (even, up to 12) are Suzuki's recursion.
for order in (1, 2, 4):
    circuit = qcore.trotter(terms, 2, time, steps=4, order=order)
    state = qcore.statevector(circuit)
    print(f"order {order}: error {1 - abs(np.vdot(exact, state)) ** 2:.2e}")

# More steps shrink the error: for order 2 it falls 16x per doubling of the steps (the
# amplitude error goes as 1/steps^2, the infidelity as its square).
for steps in (4, 8, 16):
    state = qcore.statevector(qcore.trotter(terms, 2, time, steps=steps, order=2))
    print(f"order 2, {steps:2d} steps: error {1 - abs(np.vdot(exact, state)) ** 2:.2e}")

# Phase estimation of U = e^{-iHt} for H = 0.25 Z + 0.125 Z, whose terms commute (a
# product formula is exact). The target register starts in |00>, where H = 0.375; with
# t = 2 pi, U|00> = e^{-2 pi i 3/8}|00>, so the phase is 1 - 3/8 = 5/8: exact in 3 bits.
m = 3
diagonal = [("ZI", 0.125), ("IZ", 0.25)]
t0 = 2 * np.pi


def most_likely(circuit, bits):
    """Measure the `bits` clbits (the circuit has no measurement yet) and decode the mode."""
    for j in range(bits):
        circuit.measure(j, j)  # the evaluation qubits are 0..bits
    counts = qcore.run(circuit, 200, seed=1)
    key = max(counts, key=lambda k: counts[k])
    return key, counts[key], qcore.phase_from_bits(int(key, 2), bits)


# phase_estimation(m, U) repeats U for U^(2^j): 2^m - 1 controlled copies of one step.
unitary = qcore.trotter(diagonal, 2, t0, order=2)
print("phase_estimation:          ", most_likely(qcore.phase_estimation(m, unitary), m))

# With the powers U^(2^j) given (the same evolution over 2^j * t0), each is applied once.
powers = [qcore.trotter(diagonal, 2, (2**j) * t0, order=2) for j in range(m)]
print("phase_estimation_powers:   ", most_likely(qcore.phase_estimation_powers(m, powers), m))

# Iterative phase estimation reads the same bits through one ancilla (qubit 0), with
# measurement, reset and classically conditioned phase corrections, so the circuit is
# 1 + 2 qubits wide instead of 3 + 2. It measures itself and its count keys match.
iterative = qcore.iterative_phase_estimation(m, powers)
counts = qcore.run(iterative, 200, seed=1)
key = max(counts, key=lambda k: counts[k])
print("iterative:", iterative.num_qubits, "qubits,", key, counts[key], qcore.phase_from_bits(int(key, 2), m))

try:
    qcore.trotter(terms, 2, time, order=3)  # Suzuki orders are even
except ValueError as err:
    print("ValueError:", err)
```

<!-- output: bindings/python/examples/trotter_phase.py -->
```text
order 1: error 1.21e-02
order 2: error 1.37e-04
order 4: error 8.11e-10
order 2,  4 steps: error 1.37e-04
order 2,  8 steps: error 8.43e-06
order 2, 16 steps: error 5.25e-07
phase_estimation:           ('101', 200, 0.625)
phase_estimation_powers:    ('101', 200, 0.625)
iterative: 3 qubits, 101 200 0.625
ValueError: Suzuki order 3 must be even and between 4 and 12
```
