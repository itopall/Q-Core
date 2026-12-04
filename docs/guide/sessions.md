# Interactive sessions

`run` executes a whole circuit per shot. A `Session` instead keeps **one live state**
that a program drives step by step — a game turn, a measurement whose outcome decides
the next move, a tutorial that shows the state between gates.

- `apply(circuit)` queues a bound circuit on the session's qubits and returns its
  classical bits (the circuit may measure; bits it never writes come back `False`).
  Queued gates run at the next peek or measurement, so many small `apply` calls cost
  little.
- `apply(circuit, qubits=[...])` applies a circuit narrower than the session: its
  qubit `i` acts on session qubit `qubits[i]`. It gives the same outcomes per seed as
  the full-width circuit with the gates moved there, and noise rules that name qubits
  name session qubits.
- **Peeks** never collapse the state: `probabilities()`, `probability(q)` (of reading
  1), `statevector()`, `density_matrix()`, `expectation(terms)`,
  `expectation_values(terms)` (one value per term) and `sample(shots)` (basis-state
  indices, drawn without collapsing). Terms are dense or sparse, as in
  [expectation values](expectation.md).
- `measure(q)` collapses qubit `q` and returns the outcome; `reset(q)` returns it to
  |0⟩.
- The same seed and the same sequence of calls give the same outcomes.

<!-- example: bindings/python/examples/session_game.py -->
```python
"""An interactive loop: a two-player guessing game on a live quantum state."""

import numpy as np
import qcore

s = qcore.Session(2, seed=7)

bell = qcore.Circuit(2)
bell.h(0)
bell.cx(0, 1)
s.apply(bell)  # queued; runs at the next peek or measure

# Peeking never collapses the state.
print("probabilities:", np.round(s.probabilities(), 3).tolist())
print("1000 samples:", np.bincount(s.sample(1000), minlength=4).tolist())
print(f"P(qubit 1 = 1): {s.probability(1):.3f}")

# Each round: Alice measures her qubit, Bob's guess is "same as Alice".
wins = 0
for round_ in range(5):
    alice = s.measure(0)  # collapses; same seed + same calls = same outcomes
    bob = s.measure(1)
    wins += alice == bob
    print(f"round {round_}: alice={int(alice)} bob={int(bob)}")
    s.reset(0)
    s.reset(1)
    s.apply(bell)
print(f"Bob won {wins} of 5")

# A circuit with measurements returns its classical bits.
coin = qcore.Circuit(1, 1)
coin.h(0)
coin.measure(0, 0)
print("coin flips:", [int(qcore.Session(1, seed=k).apply(coin)[0]) for k in range(8)])
```

<!-- output: bindings/python/examples/session_game.py -->
```text
probabilities: [0.5, 0.0, 0.0, 0.5]
1000 samples: [484, 0, 0, 516]
P(qubit 1 = 1): 0.500
round 0: alice=1 bob=1
round 1: alice=1 bob=1
round 2: alice=1 bob=1
round 3: alice=0 bob=0
round 4: alice=0 bob=0
Bob won 5 of 5
coin flips: [0, 0, 1, 0, 1, 1, 0, 0]
```

Sessions take `noise=` (each session is one trajectory: gates get errors as they run,
readout errors flip the reported bit, not the state) and `method="statevector"`
(default), `"mps"` (hundreds of qubits while entanglement stays low; `expectation`
and `expectation_values` take dense or sparse terms at any width, `probabilities` and
`statevector` need at most 30 qubits, `sample` at most 64, and `truncation()` reports
the truncation so far), `"density_matrix"` (at most 14
qubits; exact noise, `statevector()` raises `ValueError`) or `"stabilizer"`.

## Thousands of qubits: stabilizer sessions

`method="stabilizer"` keeps a stabilizer tableau, so a session holds up to 10 000
qubits as long as every gate is Clifford (H, S, X, Y, Z, CX, CZ, SWAP and rotations
by multiples of π/2). `probability` and `expectation` stay exact at any size (each
Pauli term is +1, −1 or 0; a sparse term such as `("ZZ", [0, n - 1], 1.0)` saves
writing an `n`-character label); `probabilities` and `statevector` need at most 30
qubits, `density_matrix` 14 and `sample` 64. `apply` raises `ValueError` for a
circuit with any other gate and leaves the session as it was, and `noise` may hold
Pauli and readout errors only. A tableau has no global phase, so `statevector()`
makes the first nonzero amplitude real and positive.

<!-- example: bindings/python/examples/session_stabilizer.py -->
```python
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
```

<!-- output: bindings/python/examples/session_stabilizer.py -->
```text
<Z_0 Z_999> = 1.0
<X...X>     = 1.0
P(player 500 reads 1) = 0.5
all agree: True
amplitudes: [(0.707+0j), 0j, 0j, 0.707j]
ValueError: op 0 is not a Clifford operation; use the state-vector backend
```

## Error correction: syndrome rounds on a session

Mid-circuit measurement and reset make a stabilizer session a natural home for an
error-correction loop: each round's `apply` resets the ancillas, entangles them with
the data and returns the measured syndrome, and the program decides the next gate from
it — a one-qubit circuit placed with `qubits=[q]`. Noise that should strike idle data
qubits can hang on an `id` gate (`Circuit.id(q)`, `gates=["id"]`), and `expectation`
peeks at a check without measuring it.

<!-- example: bindings/python/examples/qec_repetition.py -->
```python
"""A distance-3 bit-flip code on a stabilizer session: each round resets and measures
two ancillas mid-circuit, a lookup table names the flipped qubit, and a gate fixes it."""

import qcore

# Data qubits 0-2, ancillas 3 (checks Z0 Z1) and 4 (checks Z1 Z2).
noise = qcore.NoiseModel()
noise.add_pauli([("X", 0.05)], gates=["id"])  # idle bit flips, struck at each `id`
s = qcore.Session(5, seed=4, method="stabilizer", noise=noise)

syndrome_round = qcore.Circuit(5, 2)
for q in range(3):
    syndrome_round.id(q)  # an idle step: where the noise acts
for clbit, (a, b, anc) in enumerate([(0, 1, 3), (1, 2, 4)]):
    syndrome_round.reset(anc)
    syndrome_round.cx(a, anc)
    syndrome_round.cx(b, anc)
    syndrome_round.measure(anc, clbit)

x = qcore.Circuit(1)  # one X gate, placed on any session qubit by `apply(..., qubits=)`
x.x(0)
s.apply(x, qubits=[1])  # the player's move: flip the middle data qubit

# Peek: which checks fire? <Z0 Z1> and <Z1 Z2> are exact, and the state does not move.
print("<Z0 Z1>, <Z1 Z2> =", s.expectation([("IIIZZ", 1.0)]), s.expectation([("IIZZI", 1.0)]))

culprit_of = {(1, 0): 0, (1, 1): 1, (0, 1): 2}  # syndrome -> the one flip that explains it
for r in range(6):
    syndrome = tuple(int(b) for b in s.apply(syndrome_round))
    culprit = culprit_of.get(syndrome)
    if culprit is not None:
        s.apply(x, qubits=[culprit])
    print(f"round {r}: syndrome {syndrome} -> fix", "nothing" if culprit is None else culprit)
print("data reads", [int(s.measure(q)) for q in range(3)])
```

<!-- output: bindings/python/examples/qec_repetition.py -->
```text
<Z0 Z1>, <Z1 Z2> = -1.0 -1.0
round 0: syndrome (1, 1) -> fix 1
round 1: syndrome (0, 0) -> fix nothing
round 2: syndrome (0, 1) -> fix 2
round 3: syndrome (1, 1) -> fix 1
round 4: syndrome (0, 0) -> fix nothing
round 5: syndrome (0, 0) -> fix nothing
data reads [0, 0, 0]
```

A fuller game — repetition and rotated surface codes with X and Z checks over several
rounds, a matching decoder, and a Monte Carlo table of logical against physical error
rates sampled with `run(..., method="stabilizer")` — is in
`bindings/python/examples/qec/qec_game.py` (`python qec_game.py --help`).

Next: [OpenQASM 3 and Qiskit](qasm.md).
