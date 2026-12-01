"""Generate Qiskit Aer reference state vectors for Q-Core's M1 tests.

Each case is built with Qiskit (QFT and the Grover operator come from Qiskit's
own library, so they are independent of Q-Core's constructions), simulated with
AerSimulator(method="statevector"), and written to fixtures/aer/m1_statevectors.json.

Run from any directory:
    .venv-fixtures/bin/python -I tools/gen_aer_fixtures.py
Pinned versions: tools/requirements-fixtures.txt.
"""

import json
import math
import pathlib

import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, grover_operator
from qiskit_aer import AerSimulator

OUT = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "aer" / "m1_statevectors.json"


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(1, n):
        qc.cx(q - 1, q)
    return qc


def kickback(n, mask, flip):
    """Deutsch-Jozsa / Bernstein-Vazirani: inputs 0..n-1, ancilla n."""
    qc = QuantumCircuit(n + 1)
    qc.x(n)
    qc.h(range(n + 1))
    if flip:
        qc.x(n)
    for q in range(n):
        if (mask >> q) & 1:
            qc.cx(q, n)
    qc.h(range(n))
    return qc


def qft_after(n, prepare):
    qc = QuantumCircuit(n)
    prepare(qc)
    qc.append(QFTGate(n), range(n))
    return qc


def prepare_basis(x):
    def prepare(qc):
        for q in range(qc.num_qubits):
            if (x >> q) & 1:
                qc.x(q)

    return prepare


def prepare_mixed(qc):
    qc.h(0)
    qc.ry(0.7, 2)
    qc.x(4)
    qc.cx(4, 1)


def grover(n, marked, iterations):
    oracle = QuantumCircuit(n)
    for m in marked:
        zeros = [q for q in range(n) if not (m >> q) & 1]
        if zeros:
            oracle.x(zeros)
        if n == 1:
            oracle.z(0)
        else:
            oracle.mcp(math.pi, list(range(n - 1)), n - 1)
        if zeros:
            oracle.x(zeros)
    step = grover_operator(oracle)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(iterations):
        qc.compose(step, inplace=True)
    return qc


# (name, circuit, comparison). "global_phase": Q-Core's diffuser differs from
# Qiskit's grover_operator by a global phase, which no measurement can observe.
CASES = [
    ("bell", ghz(2), "exact"),
    ("ghz_5", ghz(5), "exact"),
    ("dj_constant0_n4", kickback(4, 0, False), "exact"),
    ("dj_constant1_n4", kickback(4, 0, True), "exact"),
    ("dj_balanced_n4_m11", kickback(4, 0b1011, False), "exact"),
    ("bv_n5_s22", kickback(5, 0b10110, False), "exact"),
    ("qft_n4_x5", qft_after(4, prepare_basis(5)), "exact"),
    ("qft_n5_mixed", qft_after(5, prepare_mixed), "exact"),
    ("grover_n3_m5_k2", grover(3, [5], 2), "global_phase"),
    ("grover_n4_m3_12_k2", grover(4, [3, 12], 2), "global_phase"),
    ("grover_n5_m1_7_30_k1", grover(5, [1, 7, 30], 1), "global_phase"),
]


def statevector(qc):
    sim = AerSimulator(method="statevector")
    qc = qc.copy()
    qc.save_statevector()
    result = sim.run(transpile(qc, sim, optimization_level=0)).result()
    return result.get_statevector().data


def main():
    cases = []
    for name, qc, compare in CASES:
        sv = statevector(qc)
        cases.append(
            {
                "name": name,
                "num_qubits": qc.num_qubits,
                "compare": compare,
                "amplitudes": [[float(a.real), float(a.imag)] for a in sv],
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": {
            "script": "tools/gen_aer_fixtures.py",
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "method": "AerSimulator(method='statevector'), transpile optimization_level=0",
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
