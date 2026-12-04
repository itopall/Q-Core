"""Run a Qiskit circuit on Q-Core and compare with Qiskit's own state vector.

Needs `qiskit` (`pip install qiskit`); Q-Core itself does not depend on it.
"""

import numpy as np
import qcore
from qiskit import qasm3, transpile
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

basis = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
         "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]  # fmt: skip
qc = transpile(random_circuit(5, 10, seed=1), basis_gates=basis, seed_transpiler=1)
circuit = qcore.from_qasm3(qasm3.dumps(qc))
ours = qcore.statevector(circuit)
theirs = Statevector(qc).data  # same little-endian qubit order
# OpenQASM 3 has no global phase, so compare the states up to one.
fidelity = abs(np.vdot(theirs, ours)) ** 2
print(circuit.num_qubits, f"qubits, fidelity with Qiskit: {fidelity:.6f}")
