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
