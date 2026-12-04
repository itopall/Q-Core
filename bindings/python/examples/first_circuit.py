"""Build a Bell circuit, sample it, and look at its state."""

import qcore

bell = qcore.Circuit(2, 2)  # 2 qubits, 2 classical bits
bell.h(0)
bell.cx(0, 1)
bell.measure_all()  # qubit i -> clbit i

counts = qcore.run(bell, 1000, seed=1)
print(dict(sorted(counts.items())))  # bitstrings: highest clbit first

# Without measurements, ask for the state itself.
pair = qcore.Circuit(2)
pair.h(0)
pair.cx(0, 1)
psi = qcore.statevector(pair)  # complex128 NumPy array, index = basis state
print([round(float(abs(a)) ** 2, 3) for a in psi])

# Qubit q is bit q of the index: X on qubit 0 alone gives index 1, bitstring "01".
flip = qcore.Circuit(2, 2)
flip.x(0)
flip.measure_all()
print(qcore.run(flip, 5, seed=1))
