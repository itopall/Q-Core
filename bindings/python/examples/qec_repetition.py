"""A distance-3 bit-flip code on a stabilizer session: each round resets and measures
two ancillas mid-circuit, a lookup table names the flipped qubit, and a gate fixes it."""

import qcore

# Data qubits 0-2, ancillas 3 (checks Z0 Z1) and 4 (checks Z1 Z2).
noise = qcore.NoiseModel()
noise.add_pauli([("X", 0.05)], gates=["delay"])  # idle bit flips, struck at each `delay`
s = qcore.Session(5, seed=4, method="stabilizer", noise=noise)

syndrome_round = qcore.Circuit(5, 2)
for q in range(3):
    syndrome_round.delay(0, q)  # a zero-length idle: where the noise acts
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
