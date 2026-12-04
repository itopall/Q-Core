"""Seeds make every run repeatable."""

import qcore

c = qcore.Circuit(3, 3)
for q in range(3):
    c.h(q)
c.measure_all()

a = qcore.run(c, 100, seed=42)
b = qcore.run(c, 100, seed=42)
other = qcore.run(c, 100, seed=43)
print("same seed, same counts:", a == b)
print("other seed, same counts:", a == other)
print("total shots:", sum(a.values()))
