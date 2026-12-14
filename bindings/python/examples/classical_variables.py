"""Classical variables: retry a measurement at most three times and record giving up."""

import qcore
from qcore import expr

c = qcore.Circuit(1, 2)  # clbit 0: the last outcome; clbit 1: gave up
tries = c.var("tries", "uint[2]")  # starts at 0 on every run; not part of the counts

attempt = c.body()  # a body that shares the circuit's variables
attempt.reset(0)
attempt.ry(1.3, 0)
attempt.measure(0, 0)
attempt.store(tries, tries + 1)
# Retry while fewer than three attempts were made and the last one read 0.
c.while_loop(expr.logic_and(tries < 3, expr.logic_not(expr.clbit(0))), attempt)
c.store(1, expr.logic_and(tries == 3, expr.logic_not(expr.clbit(0))))  # three failures

print(qcore.run(c, 1000, seed=3))  # keys: gave up, then the last outcome
_, probabilities, _ = qcore.outcome_average(c)  # exact, no sampling
print({k: round(p, 6) for k, p in probabilities.items()})
print([line for line in c.to_qasm3().splitlines() if "tries" in line])  # OpenQASM 3
