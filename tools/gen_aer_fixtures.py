"""Generate Qiskit Aer reference data for Q-Core's tests.

Each case is built with Qiskit (QFT, the Grover operator and the QAOA ansatz come
from Qiskit's own library, so they are independent of Q-Core's constructions),
simulated with AerSimulator(method="statevector"), and written to:

- fixtures/aer/m1_statevectors.json — M1 algorithm state vectors;
- fixtures/aer/m2_variational.json  — QAOA state vectors and cut expectations,
  plus Pauli expectation values from qiskit.quantum_info.Statevector;
- fixtures/aer/m3_qasm.json         — Qiskit circuits transpiled to Q-Core's
  basis, exported with qiskit.qasm3.dumps, with their Aer state vectors.

Run from any directory:
    .venv-fixtures/bin/python -I tools/gen_aer_fixtures.py
Pinned versions: tools/requirements-fixtures.txt.
"""

import json
import math
import pathlib

import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit.library import QFTGate, grover_operator, qaoa_ansatz
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "aer"
OUT = FIXTURES / "m1_statevectors.json"
OUT_M2 = FIXTURES / "m2_variational.json"
OUT_M3 = FIXTURES / "m3_qasm.json"

GENERATOR = {
    "script": "tools/gen_aer_fixtures.py",
    "qiskit": qiskit.__version__,
    "qiskit_aer": qiskit_aer.__version__,
    "method": "AerSimulator(method='statevector'), transpile optimization_level=0",
}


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
    OUT.write_text(json.dumps({"generator": GENERATOR, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} cases to {OUT}")
    write_m2()
    write_m3()


# ---------------------------------------------------------------- M2: variational

# (name, n, edges [(i, j, w)], reps, params [γ_0..γ_{p-1}, β_0..β_{p-1}])
QAOA_CASES = [
    ("qaoa_ring4_p1", 4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)], 1, [0.6, 0.35]),
    (
        "qaoa_weighted5_p2",
        5,
        [(0, 1, 1.0), (1, 2, 0.5), (2, 3, 2.0), (3, 4, 1.5), (4, 0, 0.7), (0, 2, 1.2)],
        2,
        [0.4, 0.9, 0.3, 0.15],
    ),
]


def zz_label(n, i, j):
    return "".join("Z" if q in (i, j) else "I" for q in reversed(range(n)))


def qaoa_state(n, edges, reps, params):
    """Qiskit's qaoa_ansatz with cost H_C = Σ (−w/2) Z_i Z_j, bound by parameter name."""
    cost = SparsePauliOp([zz_label(n, i, j) for i, j, _ in edges], [-w / 2 for _, _, w in edges])
    ansatz = qaoa_ansatz(cost, reps=reps)
    values = {}
    for p in ansatz.parameters:
        layer = int(p.name.split("[")[1].rstrip("]"))
        values[p] = params[layer] if p.name.startswith("γ") else params[reps + layer]
    return statevector(ansatz.assign_parameters(values))


def cut_observable(n, edges):
    labels = ["I" * n] + [zz_label(n, i, j) for i, j, _ in edges]
    coeffs = [sum(w / 2 for _, _, w in edges)] + [-w / 2 for _, _, w in edges]
    return SparsePauliOp(labels, coeffs)


def mixed5():
    """A 5-qubit state with non-trivial X, Y and Z correlations.

    Q-Core's test builds the same gate sequence; keep the two in sync.
    """
    qc = QuantumCircuit(5)
    for q in range(5):
        qc.ry(0.3 + 0.4 * q, q)
        qc.rx(0.2 + 0.25 * q, q)
    for q in range(4):
        qc.cx(q, q + 1)
    qc.rz(0.5, 2)
    qc.s(1)
    qc.t(3)
    qc.cx(4, 0)
    qc.h(2)
    qc.ry(0.9, 4)
    return qc


# Chosen so every expectation is far from 0 (a "returns 0" bug cannot pass) and
# most labels are asymmetric (a reversed qubit order cannot pass).
PAULI_LABELS = [
    "IIZII", "IIZZI", "IXIII", "XIIIX", "YIIIY", "IYIII", "YXZIY", "ZYIIX", "XYIIZ", "YYYYY",
]
# Weighted sum of the labels above, to check coefficients and summation.
SUM_COEFFS = [0.5, -1.25, 2.0, 0.75, -0.3, 1.1, -2.2, 0.4, 1.7, -0.9]


def write_m2():
    qaoa = []
    for name, n, edges, reps, params in QAOA_CASES:
        sv = qaoa_state(n, edges, reps, params)
        cut = Statevector(sv).expectation_value(cut_observable(n, edges))
        qaoa.append(
            {
                "name": name,
                "num_qubits": n,
                "edges": [[i, j, w] for i, j, w in edges],
                "reps": reps,
                "params": params,
                "compare": "global_phase",
                "amplitudes": [[float(a.real), float(a.imag)] for a in sv],
                "cut_expectation": float(cut.real),
            }
        )

    state = Statevector(statevector(mixed5()))
    pauli = [
        {"label": label, "expectation": float(state.expectation_value(SparsePauliOp(label)).real)}
        for label in PAULI_LABELS
    ]
    weighted = state.expectation_value(SparsePauliOp(PAULI_LABELS, SUM_COEFFS))

    payload = {
        "generator": GENERATOR,
        "qaoa": qaoa,
        "pauli_state": "mixed5",
        "pauli": pauli,
        "weighted_sum": {
            "terms": [[label, c] for label, c in zip(PAULI_LABELS, SUM_COEFFS)],
            "expectation": float(weighted.real),
        },
    }
    OUT_M2.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(qaoa)} QAOA cases and {len(pauli)} Pauli expectations to {OUT_M2}")


# ---------------------------------------------------------------- M3: OpenQASM 3 export

# Q-Core's gate set under stdgates.inc names; transpiling to it unrolls everything else.
QCORE_BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
               "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]


def to_qcore_basis(qc, level=0):
    # Level 0 keeps virtual registers; Qiskit's default level 2 applies a layout and
    # exports physical qubits `$k`.
    return transpile(qc, basis_gates=QCORE_BASIS, optimization_level=level, seed_transpiler=1)


def qft5_on_mixed():
    qc = QuantumCircuit(5)
    prepare_mixed(qc)
    qc.append(QFTGate(5), range(5))
    return qc


def qaoa_ring4_bound():
    n, edges, reps, params = QAOA_CASES[0][1:]
    cost = SparsePauliOp([zz_label(n, i, j) for i, j, _ in edges], [-w / 2 for _, _, w in edges])
    ansatz = qaoa_ansatz(cost, reps=reps)
    values = {p: params[0] if p.name.startswith("γ") else params[1] for p in ansatz.parameters}
    return ansatz.assign_parameters(values)


def bell_measured():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


# (name, circuit before transpiling, has measurements, transpiler optimization level)
M3_CASES = [
    ("random_n4_d8_s11", random_circuit(4, 8, max_operands=2, seed=11), False, 0),
    ("random_n6_d12_s29", random_circuit(6, 12, max_operands=3, seed=29), False, 0),
    ("qft5_mixed", qft5_on_mixed(), False, 0),
    ("qaoa_ring4_p1", qaoa_ring4_bound(), False, 0),
    ("grover_n4_m3_12_k2", grover(4, [3, 12], 2), False, 0),
    ("random_n5_d10_s1_laid_out", random_circuit(5, 10, seed=1), False, 2),
    ("bell_measured", bell_measured(), True, 0),
]


def write_m3():
    cases = []
    for name, qc, measured, level in M3_CASES:
        tqc = to_qcore_basis(qc, level)
        case = {"name": name, "num_qubits": tqc.num_qubits, "qasm": qasm3.dumps(tqc)}
        if not measured:
            case["compare"] = "global_phase"  # qasm3.dumps does not carry global phase
            case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(tqc)]
        cases.append(case)
    OUT_M3.write_text(json.dumps({"generator": GENERATOR, "basis": QCORE_BASIS, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} QASM cases to {OUT_M3}")


if __name__ == "__main__":
    main()
