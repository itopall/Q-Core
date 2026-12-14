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
