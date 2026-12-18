"""Trotter circuits for e^{-iHt}, and phase estimation of an evolution built from them."""

import numpy as np

import qcore

# H = ZZ + 0.5 (XI + IX) on two qubits: the terms do not commute, so a product formula
# has an error. Dense labels put the highest qubit first, as in Qiskit.
terms = [("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]
time = 1.0

# The exact e^{-iHt} from a dense matrix (little-endian: the first label letter is the
# highest qubit, which is `np.kron` order).
x, z, eye = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)
h = np.kron(z, z) + 0.5 * np.kron(x, eye) + 0.5 * np.kron(eye, x)
values, vectors = np.linalg.eigh(h)
exact = (vectors * np.exp(-1j * time * values)) @ vectors.conj().T[:, 0]

# Error 1 - |<exact|trotter>|^2 from |00>, per order, at 4 steps. Order 1 is Lie-Trotter,
# 2 is second-order Suzuki, and 4 and above (even, up to 12) are Suzuki's recursion.
for order in (1, 2, 4):
    circuit = qcore.trotter(terms, 2, time, steps=4, order=order)
    state = qcore.statevector(circuit)
    print(f"order {order}: error {1 - abs(np.vdot(exact, state)) ** 2:.2e}")

# More steps shrink the error: for order 2 it falls 16x per doubling of the steps (the
# amplitude error goes as 1/steps^2, the infidelity as its square).
for steps in (4, 8, 16):
    state = qcore.statevector(qcore.trotter(terms, 2, time, steps=steps, order=2))
    print(f"order 2, {steps:2d} steps: error {1 - abs(np.vdot(exact, state)) ** 2:.2e}")

# Phase estimation of U = e^{-iHt} for H = 0.25 Z + 0.125 Z, whose terms commute (a
# product formula is exact). The target register starts in |00>, where H = 0.375; with
# t = 2 pi, U|00> = e^{-2 pi i 3/8}|00>, so the phase is 1 - 3/8 = 5/8: exact in 3 bits.
m = 3
diagonal = [("ZI", 0.125), ("IZ", 0.25)]
t0 = 2 * np.pi


def most_likely(circuit, bits):
    """Measure the `bits` clbits (the circuit has no measurement yet) and decode the mode."""
    for j in range(bits):
        circuit.measure(j, j)  # the evaluation qubits are 0..bits
    counts = qcore.run(circuit, 200, seed=1)
    key = max(counts, key=lambda k: counts[k])
    return key, counts[key], qcore.phase_from_bits(int(key, 2), bits)


# phase_estimation(m, U) repeats U for U^(2^j): 2^m - 1 controlled copies of one step.
unitary = qcore.trotter(diagonal, 2, t0, order=2)
print("phase_estimation:          ", most_likely(qcore.phase_estimation(m, unitary), m))

# With the powers U^(2^j) given (the same evolution over 2^j * t0), each is applied once.
powers = [qcore.trotter(diagonal, 2, (2**j) * t0, order=2) for j in range(m)]
print("phase_estimation_powers:   ", most_likely(qcore.phase_estimation_powers(m, powers), m))

# Iterative phase estimation reads the same bits through one ancilla (qubit 0), with
# measurement, reset and classically conditioned phase corrections, so the circuit is
# 1 + 2 qubits wide instead of 3 + 2. It measures itself and its count keys match.
iterative = qcore.iterative_phase_estimation(m, powers)
counts = qcore.run(iterative, 200, seed=1)
key = max(counts, key=lambda k: counts[k])
print("iterative:", iterative.num_qubits, "qubits,", key, counts[key], qcore.phase_from_bits(int(key, 2), m))

try:
    qcore.trotter(terms, 2, time, order=3)  # Suzuki orders are even
except ValueError as err:
    print("ValueError:", err)
