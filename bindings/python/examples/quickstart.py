"""The README's quickstart: sample a Bell pair."""

import qcore

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
print(qcore.run(bell, 1000, seed=1))
