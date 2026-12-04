# Interactive sessions

`run` executes a whole circuit per shot. A `Session` instead keeps **one live state**
that a program drives step by step — a game turn, a measurement whose outcome decides
the next move, a tutorial that shows the state between gates.

- `apply(circuit)` queues a bound circuit on the session's qubits and returns its
  classical bits (the circuit may measure). Queued gates run at the next peek or
  measurement, so many small `apply` calls cost little.
- **Peeks** never collapse the state: `probabilities()`, `probability(q)` (of reading
  1), `statevector()`, `density_matrix()`, `expectation(terms)` and `sample(shots)`
  (basis-state indices, drawn without collapsing).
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
(default), `"mps"` (hundreds of qubits while entanglement stays low;
`probabilities` and `statevector` then need at most 30 qubits, `sample` at most 64,
and `truncation()` reports the truncation so far) or `"density_matrix"` (at most 14
qubits; exact noise, `statevector()` raises `ValueError`).

Next: [OpenQASM 3 and Qiskit](qasm.md).
