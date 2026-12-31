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

## Odds, links and saves

A game rarely wants amplitudes. It wants odds it can set and read, two things that agree
in a chosen share of cases, a look ahead, and a save. The session has the same calls as
the Godot extension ([Making a game with QCoreSession](godot-games.md) explains them):

- `prepare(qubits, weights)` gives unused qubits the odds `weights[i] / sum(weights)`, and
  `odds(qubits)` reads them back, outcome `i` having bit `j` for `qubits[j]`.
- `link(a, b, agreement)` ties an unused qubit `b` to `a`, so that both agree in that
  share of measurements; `correlation(a, b)` reads how strongly two qubits are tied.
- `wave(qubits)` returns `(x, y)`: whether two ways of reaching an outcome will add up or
  cancel when they meet. For one qubit, `(1 + x) / 2` is the probability of 0 after an `h`.
- `fork(seed)` copies the session with draws of its own; `save()` returns bytes, and
  `Session.restore(data)` continues from them with the same outcomes. A session with noise,
  shared state, or the MPS or stabilizer method cannot be saved.
- `rotate_if(rotation, controls, qubit, angle)` turns `qubit` with `"RX"`, `"RY"`, `"RZ"` or
  `"P"` only where every qubit in `controls` is 1.
- `entanglement(a, b)` is how entangled two qubits are, from 0 to 1 in any basis, on either
  method; `entanglement_with_rest(qubit)` is how tied one qubit is to all the others, on a pure
  session.
- `fade(qubit, amount)` makes a qubit forget, on `method="density_matrix"`.

A refused call raises `ValueError` and keeps the odds. Checking that a qubit is unused reads
the state, which runs the queued gates, so later amplitudes may differ in the last bits.

<!-- example: bindings/python/examples/session_odds.py -->
```python
"""Odds, a link, a wave and a save: what a game asks of a session.

A thief takes two corridors at once and a camera notes which one; three rooms hold
treasure at 50, 30 and 20 %.
"""

import qcore

CORRIDOR, CAMERA = 0, 1
for right in (0.5, 0.8, 1.0):  # how often the camera is right: 0.5 is a guess
    s = qcore.Session(2, seed=7)
    corridors = qcore.Circuit(2)
    corridors.h(CORRIDOR)
    s.apply(corridors)
    s.link(CORRIDOR, CAMERA, right)

    # When the corridors meet, the odds of the left one are known in advance...
    x, y = s.wave([CORRIDOR])
    # ...and a copy can try it without touching the session.
    ahead = s.fork(1)
    ahead.apply(corridors)
    print(f"camera {right:.0%}: left {(1 + x) / 2:.0%}, tried on a copy {ahead.odds([CORRIDOR])[0]:.0%}")

rooms = qcore.Session(2, seed=7)
rooms.prepare([0, 1], [5, 3, 2])
print("rooms:", " ".join(f"{p:.0%}" for p in rooms.odds([0, 1])))

# A save holds the generator, so a loaded game opens the same room.
loaded = qcore.Session.restore(rooms.save())
look = lambda s: int(s.measure(0)) + 2 * int(s.measure(1))
print("the same room after a load:", look(rooms) == look(loaded))
```

prints

<!-- output: bindings/python/examples/session_odds.py -->
```text
camera 50%: left 100%, tried on a copy 100%
camera 80%: left 90%, tried on a copy 90%
camera 100%: left 50%, tried on a copy 50%
rooms: 50% 30% 20% 0%
the same room after a load: True
```

## Keeping a score: classical state across calls

By default every `apply` gets its own classical register, which starts all `False`,
and its [variables](circuits.md#classical-variables-and-expressions) start at their `init`. `share` gives the session a
register and variables that **persist across calls**, so a turn can branch on the
outcome the previous turn measured, or on a counter the session keeps:

- `share(template)` takes the template circuit's clbits and `vars` (its qubits and ops
  are ignored); `share(clbits=n)` takes `n` clbits and no variables. Calling it again
  replaces the shared state.
- `circuit()` returns an empty circuit of the session's width with the shared clbits
  and variables; the template's `Var` objects work in it and in its `body()`.
- A call whose clbits are at most the shared register's (its clbit `i` is shared clbit
  `i`) and whose variables are the first shared ones starts from their current values
  and writes them back when it succeeds; it still returns its own clbits. A circuit
  with no clbits and no variables always fits; any other raises `ValueError` before
  anything runs. A call that fails part-way (a division by zero, a `while` over the
  iteration limit) leaves the shared state as it was.
- Between calls, `register` (a list of bools), `set_register(bits)`, `value(var)` and
  `set_value(var, v)` read and write it; `measure(q)` and `reset(q)` never touch it.
- It works on every method, with and without noise. Noiseless, a circuit split across
  calls gives the same register, variables and state as the whole circuit in one call
  (within rounding with fusion); under noise its outcomes have the same distribution,
  but not the same draws per seed: the draws come in a different order
  (`docs/session-state.md`, D5).

<!-- example: bindings/python/examples/session_score.py -->
```python
"""A game loop on shared classical state: each turn's `apply` branches on the coin the
previous turn measured, and the session keeps the score between turns."""

import qcore
from qcore import expr

template = qcore.Circuit(1, 1)  # clbit 0: the last coin
score = template.var("score", "uint[4]")  # starts at 0; kept across calls

s = qcore.Session(1, seed=11)
s.share(template)  # the session now owns clbit 0 and `score`

turn = s.circuit()  # the session's width, clbits and variables
hot = turn.body()  # after heads: a coin biased toward heads
hot.reset(0)
hot.ry(2.2, 0)
fair = turn.body()  # after tails: a fair coin
fair.reset(0)
fair.h(0)
turn.if_else(expr.clbit(0), hot, fair)  # reads the previous turn's coin
turn.measure(0, 0)
heads = turn.body()
heads.store(score, score + 1)
turn.if_else(expr.clbit(0), heads)

for t in range(8):
    coin = s.apply(turn)[0]  # the same circuit every turn; the session carries the state
    print(f"turn {t}: {'heads' if coin else 'tails'}, score {s.value(score)}")

# Between calls the program reads and writes the shared state.
print("register:", s.register)
s.set_value(score, 0)  # a new game: clear the score
s.set_register([False])  # and start on a fair coin
print("after reset:", s.value(score), s.register)

# A circuit whose clbits do not fit the shared register is refused before it runs.
try:
    s.apply(qcore.Circuit(1, 2))
except ValueError as err:
    print("ValueError:", err)
```

<!-- output: bindings/python/examples/session_score.py -->
```text
turn 0: heads, score 1
turn 1: heads, score 2
turn 2: heads, score 3
turn 3: tails, score 3
turn 4: heads, score 4
turn 5: heads, score 5
turn 6: heads, score 6
turn 7: tails, score 6
register: [False]
after reset: 0 [False]
ValueError: the circuit's clbits or variables do not match the classical state it was given
```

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
