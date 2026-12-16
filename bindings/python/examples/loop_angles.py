"""Loop angles, float variables and single bits of a uint."""

import qcore

c = qcore.Circuit(1, 2)  # clbit 0: the qubit; clbit 1: a flag computed from variables
# Each iteration rotates by 0.1 + 0.2 * i, where i is the loop's value: 0, 1, 2, 3.
body = c.body(loop_body=True)
body.ry(0.1 + 0.2 * qcore.LoopVar(), 0)
c.for_loop(range(4), body)
c.measure(0, 0)

total = c.var("total", "float", 0.1 * 4 + 0.2 * (0 + 1 + 2 + 3))  # the summed angle
flags = c.var("flags", "uint[4]")
c.store(flags[2], -total < -1.5)  # set bit 2 of flags: the sum exceeds 1.5
c.store(1, flags[2])

print(qcore.run(c, 1000, seed=5))  # keys: flag, then the qubit
_, probabilities, _ = qcore.outcome_average(c)  # exact: sin(1.6 / 2) ** 2 for "1"
print({k: round(p, 6) for k, p in probabilities.items()})
print(c.to_qasm3().splitlines()[3:])  # OpenQASM 3
