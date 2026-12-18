"""Generate Qiskit Aer reference data for Q-Core's tests.

Each case is built with Qiskit (QFT, the Grover operator and the QAOA ansatz come
from Qiskit's own library, so they are independent of Q-Core's constructions),
simulated with AerSimulator(method="statevector"), and written to:

- fixtures/aer/m1_statevectors.json — M1 algorithm state vectors;
- fixtures/aer/m2_variational.json  — QAOA state vectors and cut expectations,
  plus Pauli expectation values from qiskit.quantum_info.Statevector;
- fixtures/aer/m3_qasm.json         — Qiskit circuits transpiled to Q-Core's
  basis, exported with qiskit.qasm3.dumps, with their Aer state vectors;
- fixtures/aer/m3_qasm_constructs.json — qiskit.qasm3.dumps output with `input`
  parameters, custom `gate` definitions and (rewritten) multi-controlled phases,
  with Aer state vectors of the bound circuits;
- fixtures/aer/m3_qasm_modifiers.json — affine angle expressions as qasm3.dumps writes
  them, and `inv @` / `pow(k) @` / `negctrl @` calls (Qiskit 2.6 writes no modifiers,
  so those call lines are Qiskit's text rewritten), with Aer state vectors of
  circuits built from Qiskit's own `inverse()`, `power()` and `ctrl_state`;
- fixtures/aer/m3_qasm_controlled.json — qiskit.qasm3.dumps output, unmodified, with
  controlled standard gates (ccx, cswap, ch, cy, crx/cry/crz, cu, U, sx) and the
  `gate mcphase…` / `mcx` / controlled-gate definitions Qiskit writes for
  MCPhaseGate, MCXGate and other controlled gates, with Aer state vectors of the
  bound circuits;
- fixtures/aer/m5_noise.json        — measured circuits with Qiskit noise models
  (depolarizing_error, pauli_error, amplitude_damping_error, phase_damping_error,
  thermal_relaxation_error, ReadoutError) and their exact outcome probabilities
  from AerSimulator(method="density_matrix");
- fixtures/aer/m6_stabilizer.json   — Qiskit random_clifford circuits (up to 60 qubits)
  transpiled to Q-Core's Clifford gates, with exact Pauli expectation values from
  qiskit.quantum_info.StabilizerState.
- fixtures/aer/m7_mps.json          — low-entanglement circuits on 24–48 qubits
  (Ising Trotter steps, a random brickwork, a QAOA ring, a QFT block among distant
  controlled phases) in Q-Core's basis, with Pauli expectation values from
  AerSimulator(method="matrix_product_state") at its default truncation.
- fixtures/aer/noise_rules.json     — measured circuits with noise per gate name and
  qubits (add_quantum_error / add_all_qubit_quantum_error, replayed in the spec's
  order), two-qubit Kraus errors
  (kraus_error, tensor products of one-qubit errors) and thermal relaxation with an
  excited-state population, with exact outcome probabilities from
  AerSimulator(method="density_matrix").
- fixtures/aer/m8_density_matrix.json — the M5 noise circuits and the noise-rule
  circuits (plus one with mid-circuit resets) without measurements, with the exact
  density matrix from AerSimulator(method="density_matrix") (save_density_matrix),
  the outcome probabilities after readout errors, and Pauli expectations Tr(ρP).
- fixtures/aer/m9_noise_parity.json — measured circuits whose noise specs are replayed
  on Aer call by call (composition order, qubit-specific chains, errors on measure and
  reset, per-qubit readout, three-qubit errors on mcphase, ideal errors), with exact
  outcome probabilities checked against Aer's own sampled counts, one deterministic
  case from Aer's counts, and Aer probes Q-Core cannot run (correlated readout).
- fixtures/aer/delay_noise.json     — measured circuits with `delay` ops (Qiskit's own
  `qasm3.dumps` text) under errors named `delay` and thermal relaxation over each
  delay's duration (qiskit_aer.noise.passes.RelaxationNoisePass on Delay, applied to
  the circuit), with exact outcome probabilities from AerSimulator(method="density_matrix"),
  each checked against Aer's sampled counts with the pass installed as
  `NoiseModel.from_backend` does; plus a probe that Aer adds no idle error by itself.
- fixtures/aer/estimator.json       — circuits, Pauli observables and noise models with
  the exact mean and per-shot variance of Q-Core's shot-based estimator (qubit-wise
  commuting groups, basis change, measurement), each group's outcome distribution
  from AerSimulator(method="density_matrix"), plus the exact noiseless value from
  qiskit.quantum_info.Statevector.
- fixtures/aer/m11_feed_forward.json — dynamic circuits (teleportation, one repeat-until-success
  round, a three-qubit bit-flip code), Qiskit's own qasm3.dumps text with if_test on a
  clbit, if_test on register values and if_else, each noiseless and noisy (one case with a
  readout error that a later if_test reads): the exact probability of each final clbit string
  and the outcome-averaged state from a deferred-measurement twin on
  AerSimulator(method="density_matrix"), each outcome path's normalised state, Pauli
  expectations, and the probe that Aer's conditions read the misread bit. The generator
  checks every case against Aer's own run of the dynamic circuit (counts, shot states).
- fixtures/aer/m12_control_flow.json — classical control flow (repeat-until-success as a
  while_loop and as a for_loop with break_loop, bit-flip syndrome rounds as a for_loop, one
  with continue_loop, a switch syndrome decoder), Qiskit's own qasm3.dumps text, each
  noiseless and noisy (one case with a readout error that the switch reads): the exact
  probability of each final clbit string and the outcome-averaged state from the outcome tree
  (gate segments on AerSimulator(method="density_matrix"), measurements and readout flips
  split between them; while paths below 1e-15 dropped and their total recorded), Pauli
  expectations. The generator checks every case against Aer's own run of the dynamic circuit.
- fixtures/aer/m13_variational.json — variational and time-evolution references (M13):
  parametric circuits in Q-Core's basis with exact Pauli expectations and parameter-shift
  gradients from AerSimulator(method="statevector") (checked against central finite
  differences), LieTrotter and SuzukiTrotter(order=2) state vectors (checked against the
  explicit product formula and distinguished from the exact exponential), and
  phase_estimation exact evaluation-register probabilities and 4096-shot counts (checked
  within 5σ).
- fixtures/aer/m23_variational_extensions.json — M23 references: exact Hessians from the
  second-order parameter-shift rule on AerSimulator(method="statevector") expectation values
  (checked against four-point finite differences), Fubini-Study metric tensors from derivative
  states built with qiskit.quantum_info.Statevector (checked against the fidelity Hessian)
  with a regularised natural-gradient direction, SuzukiTrotter(order=4|6) state vectors
  (checked against Suzuki's recursion), and iterative phase estimation with if_test, measure
  and reset: exact clbit probabilities from the deferred-measurement twin on the
  density_matrix method (equal to phase_estimation's marginals) and 4096-shot counts.
- fixtures/aer/m17_shor.json — Shor order-finding reference for a=7, n=15, m=8 (M17):
  exact evaluation-register probabilities from qiskit.circuit.library.phase_estimation
  with a UnitaryGate permutation, and an independent Gray-code controlled-multiplication
  circuit in Q-Core's basis plus ctrl(4) @ p(pi) checked against it.

Run from any directory:
    .venv-fixtures/bin/python -I tools/gen_aer_fixtures.py
Pinned versions: tools/requirements-fixtures.txt.
"""

import json
import math
import pathlib
import re

import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import HGate, MCPhaseGate, PhaseGate, RYGate, U1Gate, U2Gate, U3Gate, XGate, ZGate, QFTGate, efficient_su2, grover_operator, qaoa_ansatz
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import Target
from qiskit_aer import AerSimulator

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "aer"
OUT = FIXTURES / "m1_statevectors.json"
OUT_M2 = FIXTURES / "m2_variational.json"
OUT_M3 = FIXTURES / "m3_qasm.json"
OUT_M3_CONSTRUCTS = FIXTURES / "m3_qasm_constructs.json"
OUT_M3_MODIFIERS = FIXTURES / "m3_qasm_modifiers.json"
OUT_M3_CONTROLLED = FIXTURES / "m3_qasm_controlled.json"
OUT_M5 = FIXTURES / "m5_noise.json"
OUT_M6 = FIXTURES / "m6_stabilizer.json"
OUT_M7 = FIXTURES / "m7_mps.json"
OUT_NOISE_RULES = FIXTURES / "noise_rules.json"
OUT_M8 = FIXTURES / "m8_density_matrix.json"
OUT_M9 = FIXTURES / "m9_noise_parity.json"
OUT_ESTIMATOR = FIXTURES / "estimator.json"
OUT_DELAY = FIXTURES / "delay_noise.json"
OUT_M11 = FIXTURES / "m11_feed_forward.json"
OUT_M12 = FIXTURES / "m12_control_flow.json"
OUT_M13 = FIXTURES / "m13_variational.json"
OUT_M15 = FIXTURES / "m15_classical_variables.json"
OUT_M21 = FIXTURES / "m21_classical_extensions.json"
OUT_M17_SHOR = FIXTURES / "m17_shor.json"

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
    write_m3_constructs()
    write_m3_modifiers()
    write_m3_controlled()
    write_m5()
    write_m6()
    write_m7()
    write_noise_rules()
    write_m8()
    write_m9()
    write_delay()
    write_estimator()
    write_m11()
    write_m12()
    write_m13()
    write_m15()
    write_m21()
    write_m23()
    write_m17_amplitude()
    write_m17_shor()
    write_m17_simon()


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



# M3 constructs: `input` parameters, `gate` definitions, multi-controlled phases.


def qaoa_line4_p2_unbound():
    cost = SparsePauliOp([zz_label(4, 0, 1), zz_label(4, 1, 2), zz_label(4, 2, 3)], [-0.5, -1.0, -0.25])
    return to_qcore_basis(qaoa_ansatz(cost, reps=2))


def custom_gates_n4():
    # Not transpiled, so qasm3.dumps writes `gate` definitions: a plain one, a
    # parameterised one, and one whose body calls both.
    bell = QuantumCircuit(2, name="bell")
    bell.h(0)
    bell.cx(0, 1)
    b = Parameter("b")
    pair = QuantumCircuit(2, name="pair")
    pair.ry(b, 0)
    pair.cz(0, 1)
    pair.rz(b / 2, 1)
    pair.cp(-b, 1, 0)
    layer = QuantumCircuit(3, name="layer")
    layer.append(bell.to_gate(), [0, 1])
    layer.append(pair.assign_parameters([0.7]).to_gate(), [1, 2])
    layer.t(2)
    qc = QuantumCircuit(4)
    qc.append(layer.to_gate(), [0, 1, 2])
    qc.append(pair.assign_parameters([-1.3]).to_gate(), [3, 0])
    qc.append(bell.to_gate(), [2, 3])
    return qc


def custom_gate_with_inputs_n3():
    # A parameterised gate called with `input` parameters.
    a = Parameter("a")
    rot = QuantumCircuit(2, name="rot")
    rot.rx(a, 0)
    rot.cx(0, 1)
    rot.rz(-2 * a, 1)
    theta, phi = Parameter("theta"), Parameter("phi")
    qc = QuantumCircuit(3)
    # Not |+>: rx would only add a global phase to that eigenstate.
    qc.ry(0.4, 0)
    qc.h(1)
    qc.ry(-0.9, 2)
    qc.append(rot.assign_parameters({a: 3 * theta}).to_gate(), [0, 1])
    qc.append(rot.assign_parameters({a: phi / 2}).to_gate(), [2, 1])
    qc.ry(theta, 2)
    return qc


def with_mcphase(qc):
    """`qc` in Q-Core's basis with multi-controlled phases kept, as Q-Core exports it.

    Qiskit 2.6 neither writes nor reads `ctrl @` modifiers: `qasm3.dumps` either
    decomposes MCPhaseGate in a `gate` definition (with gates outside Q-Core's set)
    or, when `mcphase` is declared a basis gate, calls it without a definition. The
    second form is rewritten to `ctrl(n) @ p(λ)`, the only change to Qiskit's text.
    """
    lam = Parameter("λ")
    target = Target.from_configuration(
        basis_gates=QCORE_BASIS + ["mcphase"],
        num_qubits=qc.num_qubits,
        custom_name_mapping={"mcphase": MCPhaseGate(lam, qc.num_qubits - 1)},
    )
    tqc = transpile(qc, target=target, optimization_level=0, seed_transpiler=1)
    text = qasm3.dumps(tqc, basis_gates=["mcphase"])
    assert "gate " not in text, text

    def ctrl(m):
        operands = m.group(2).split(", ")
        return f"ctrl({len(operands) - 1}) @ p({m.group(1)}) {m.group(2)};"

    text, count = re.subn(r"^mcphase\((.*)\) (.*);$", ctrl, text, flags=re.MULTILINE)
    assert count > 0 and "mcphase" not in text, text
    return tqc, text


# (name, circuit, parameter values in circuit.parameters order — the order in which
# qasm3.dumps declares the inputs — or None for a bound circuit)
M3_CONSTRUCT_CASES = [
    ("qaoa_line4_p2_params", qaoa_line4_p2_unbound(), [0.31, -0.62, 0.45, 1.17]),
    ("efficient_su2_n3_params", to_qcore_basis(efficient_su2(3, reps=1)),
     [0.1 + 0.37 * k * (-1) ** k for k in range(12)]),
    ("custom_gates_n4", custom_gates_n4(), None),
    ("custom_gate_inputs_n3", custom_gate_with_inputs_n3(), [0.83, -0.29]),
]

# Grover with the oracle's multi-controlled Z kept as one op.
M3_MCZ_CASES = [
    ("grover_n4_m3_12_k2_mcz", grover(4, [3, 12], 2)),
    ("grover_n5_m1_7_30_k1_mcz", grover(5, [1, 7, 30], 1)),
]


def write_m3_constructs():
    cases = []
    for name, qc, values in M3_CONSTRUCT_CASES:
        case = {"name": name, "num_qubits": qc.num_qubits, "qasm": qasm3.dumps(qc)}
        if values is not None:
            assert len(values) == qc.num_parameters, name
            case["params"] = values
            qc = qc.assign_parameters(values)
        case["compare"] = "global_phase"
        case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(qc)]
        cases.append(case)
    for name, qc in M3_MCZ_CASES:
        tqc, text = with_mcphase(qc)
        case = {"name": name, "num_qubits": tqc.num_qubits, "qasm": text, "compare": "global_phase"}
        case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(tqc)]
        cases.append(case)
    OUT_M3_CONSTRUCTS.write_text(json.dumps({"generator": GENERATOR, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} QASM construct cases to {OUT_M3_CONSTRUCTS}")


# M3 modifiers: affine angle expressions, `inv @`, `pow(k) @`, `negctrl @`.


def _blk_circuit(a=None):
    """A three-qubit block named `blk`, with a rotation by `a` inside when given."""
    body = QuantumCircuit(3, name="blk")
    body.h(0)
    body.t(0)
    body.cx(0, 1)
    body.rx(0.7 if a is None else a, 1)
    body.cp(1.1, 2, 0)
    body.s(2)
    body.swap(1, 2)
    body.ry(-0.4, 0)
    body.rz(2.3 if a is None else a + 0.3, 2)
    body.cz(1, 0)
    return body


def _prep(qc):
    # Not computational-basis states, so a wrong sign or order changes the state.
    qc.ry(0.4, 0)
    qc.h(1)
    qc.ry(-0.9, 2)
    qc.rx(0.35, 1)


def affine_expressions_n3():
    theta, phi = Parameter("theta"), Parameter("phi")
    qc = QuantumCircuit(3)
    _prep(qc)
    qc.rz(2 * theta - math.pi / 4, 0)
    qc.rx(theta + phi + 1, 1)
    qc.p(phi / 2 - theta, 2)
    qc.cp(theta - 1, 0, 2)
    qc.ry(0.5 - theta, 1)
    qc.cx(1, 2)
    qc.rz(3 * phi + 0.25, 2)
    return qc


def affine_custom_gate_n3():
    # The gate body holds `a + 0.3`; it is called with affine arguments.
    a = Parameter("a")
    theta, phi = Parameter("theta"), Parameter("phi")
    qc = QuantumCircuit(3)
    _prep(qc)
    qc.append(_blk_circuit(a).assign_parameters({a: theta - 1}).to_gate(), [0, 1, 2])
    qc.append(_blk_circuit(a).assign_parameters({a: phi / 2 + 0.5}).to_gate(), [2, 0, 1])
    return qc


def _modifier_case(name, circuit, replacements, values=None):
    """`circuit(marked)`: with `marked`, the circuit whose `qasm3.dumps` text is
    rewritten (each marker line becomes its modifier line); otherwise the reference
    circuit built from Qiskit's own `inverse()`, `power()` or `ctrl_state`."""
    text = qasm3.dumps(circuit(True))
    for old, new in replacements.items():
        if old.startswith("re:"):  # a call whose gate name Qiskit generates
            text, count = re.subn("^" + old[3:] + "$", new, text, flags=re.MULTILINE)
            assert count == 1, (old, text)
        else:
            assert text.count("\n" + old + "\n") == 1, (old, text)
            text = text.replace("\n" + old + "\n", "\n" + new + "\n")
    ref = circuit(False)
    case = {"name": name, "num_qubits": ref.num_qubits, "qasm": text, "compare": "global_phase"}
    if values is not None:
        case["params"] = values
        ref = ref.assign_parameters(values)
    case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(ref)]
    return case


def modifier_cases():
    def inv_circuit(marked):
        qc = QuantumCircuit(3)
        _prep(qc)
        blk = _blk_circuit().to_gate()
        qc.append(blk if marked else blk.inverse(), [0, 1, 2])
        qc.append(blk if marked else blk.inverse(), [2, 0, 1])
        qc.rx(0.2, 1)
        return qc

    def pow_circuit(marked):
        qc = QuantumCircuit(3)
        _prep(qc)
        blk = _blk_circuit().to_gate()
        qc.append(blk if marked else blk.power(3), [0, 1, 2])
        qc.append(blk if marked else blk.power(-2), [2, 0, 1])
        qc.rx(0.2, 1)
        return qc

    def inv_affine_circuit(marked):
        # The block's rotation takes the affine argument 2*theta - 1.
        a, theta = Parameter("a"), Parameter("theta")
        gate = _blk_circuit(a).assign_parameters({a: 2 * theta - 1}).to_gate()
        qc = QuantumCircuit(3)
        _prep(qc)
        qc.append(gate if marked else gate.inverse(), [1, 2, 0])
        qc.ry(0.3, 0)
        return qc

    def negctrl_circuit(marked):
        qc = QuantumCircuit(3)
        _prep(qc)
        if marked:
            qc.cp(0.83, 0, 1)
            qc.cx(1, 2)
            qc.cz(2, 0)
            qc.cp(1.27, 1, 2)
            qc.cp(1.9, 0, 2)
        else:
            qc.append(PhaseGate(0.83).control(1, ctrl_state=0), [0, 1])
            qc.append(XGate().control(1, ctrl_state=0), [1, 2])
            qc.append(ZGate().control(1, ctrl_state=0), [2, 0])
            # q[0] must be 1 and q[1] must be 0: ctrl_state bit k is control k.
            qc.append(PhaseGate(1.27).control(2, ctrl_state=1), [0, 1, 2])
            qc.append(ZGate().control(2, ctrl_state=0), [0, 1, 2])
        qc.rx(0.2, 1)
        return qc

    def u_gates_circuit(marked):
        qc = QuantumCircuit(3)
        _prep(qc)
        u1, u2, u3 = U1Gate(0.3), U2Gate(0.4, 0.5), U3Gate(0.9, -0.2, 0.5)
        qc.append(u1 if marked else u1.inverse(), [0])
        qc.append(u2 if marked else u2.power(3), [1])
        qc.append(u3 if marked else u3.control(1), [1, 0] if not marked else [2])
        qc.append(U1Gate(1.1) if marked else U1Gate(1.1).control(1, ctrl_state=0), [2] if marked else [0, 2])
        qc.append(U2Gate(-0.6, 1.2) if marked else U2Gate(-0.6, 1.2).inverse().control(2), [1] if marked else [0, 2, 1])
        qc.rx(0.2, 1)
        return qc

    return [
        _modifier_case(
            "u_gates_n3", u_gates_circuit,
            {"u1(0.3) q[0];": "inv @ u1(0.3) q[0];",
             "u2(0.4, 0.5) q[1];": "pow(3) @ u2(0.4, 0.5) q[1];",
             "u3(0.9, -0.2, 0.5) q[2];": "ctrl @ u3(0.9, -0.2, 0.5) q[1], q[0];",
             "u1(1.1) q[2];": "negctrl @ u1(1.1) q[0], q[2];",
             "u2(-0.6, 1.2) q[1];": "inv @ ctrl(2) @ u2(-0.6, 1.2) q[0], q[2], q[1];"}),
        _modifier_case(
            "inv_custom_gate_n3", inv_circuit,
            {"blk q[0], q[1], q[2];": "inv @ blk q[0], q[1], q[2];",
             "blk q[2], q[0], q[1];": "inv @ blk q[2], q[0], q[1];"}),
        _modifier_case(
            "pow_custom_gate_n3", pow_circuit,
            {"blk q[0], q[1], q[2];": "pow(3) @ blk q[0], q[1], q[2];",
             "blk q[2], q[0], q[1];": "pow(-2) @ blk q[2], q[0], q[1];"}),
        _modifier_case(
            "inv_affine_gate_argument_n3", inv_affine_circuit,
            {r"re:(_blk_\d+\(theta\) q\[1\], q\[2\], q\[0\]);": r"inv @ \1;"},
            values=[0.62]),
        _modifier_case(
            "negctrl_n3", negctrl_circuit,
            {"cp(0.83) q[0], q[1];": "negctrl @ p(0.83) q[0], q[1];",
             "cx q[1], q[2];": "negctrl @ x q[1], q[2];",
             "cz q[2], q[0];": "negctrl @ z q[2], q[0];",
             "cp(1.27) q[1], q[2];": "ctrl @ negctrl @ p(1.27) q[0], q[1], q[2];",
             "cp(1.9) q[0], q[2];": "negctrl(2) @ z q[0], q[1], q[2];"}),
    ]


def write_m3_modifiers():
    cases = []
    # Values in `qc.parameters` order (phi, theta), the order qasm3.dumps declares inputs.
    for name, qc, values in [
        ("affine_expressions_n3", affine_expressions_n3(), [-1.21, 0.37]),
        ("affine_custom_gate_n3", affine_custom_gate_n3(), [-1.21, 0.37]),
    ]:
        assert qc.num_parameters == len(values), name
        case = {"name": name, "num_qubits": qc.num_qubits, "qasm": qasm3.dumps(qc),
                "compare": "global_phase", "params": values}
        case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(qc.assign_parameters(values))]
        cases.append(case)
    cases.extend(modifier_cases())
    OUT_M3_MODIFIERS.write_text(json.dumps({"generator": GENERATOR, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} QASM modifier cases to {OUT_M3_MODIFIERS}")


# M3 controlled gates: Qiskit's own text for controlled and multi-controlled gates.


def _prep4(qc):
    """Distinct non-zero amplitudes on the first four qubits, so phases show."""
    for q, (a, b) in enumerate([(0.31, 0.4), (1.17, -1.3), (-0.83, 0.9), (2.05, 2.2)]):
        qc.ry(a, q)
        qc.rz(b, q)
    qc.cx(0, 2)
    qc.cx(3, 1)


def mcphase_n5():
    qc = QuantumCircuit(5)
    _prep4(qc)
    qc.h(4)
    qc.mcp(0.3, [0, 1, 2], 3)
    qc.mcp(-1.1, [1, 3], 4)
    qc.mcp(math.pi, [0, 1, 2, 3], 4)
    return qc


def mcphase_params_n4():
    t, u = Parameter("t"), Parameter("u")
    qc = QuantumCircuit(4)
    _prep4(qc)
    qc.mcp(t, [0, 1], 2)
    # A bare parameter per call: Qiskit 2.6 fails on an mcphase angle with two
    # parameters, and for an expression such as `2*u - 0.5` it writes a definition
    # whose body already holds the expression and passes the expression again at the
    # call, so its text applies it twice.
    qc.mcp(u, [3, 2, 0], 1)
    return qc


def controlled_std_n4():
    qc = QuantumCircuit(4)
    _prep4(qc)
    qc.ccx(0, 1, 2)
    qc.mcx([0, 1, 3], 2)
    qc.ch(2, 3)
    qc.cy(1, 0)
    qc.crx(0.61, 0, 3)
    qc.cry(-1.4, 3, 2)
    qc.crz(2.3, 1, 0)
    qc.cu(0.37, -0.82, 1.74, 0.55, 2, 1)
    qc.cswap(3, 0, 2)
    qc.u(0.1, 0.2, 0.3, 1)
    qc.sx(3)
    qc.append(RYGate(0.5).control(2), [0, 1, 2])
    qc.append(HGate().control(2, ctrl_state=1), [3, 1, 0])
    qc.append(XGate().control(1, ctrl_state=0), [2, 1])
    return qc


def controlled_u_gates_n3():
    """`u1`, `u2` and `u3` as Qiskit writes them (bare calls) and their controlled forms,
    which Qiskit writes as `cu1`, `cu2`, `ccu3` gate definitions."""
    qc = QuantumCircuit(3)
    qc.ry(0.4, 0)
    qc.h(1)
    qc.ry(-0.9, 2)
    qc.rz(0.7, 0)
    qc.append(U1Gate(0.3), [0])
    qc.append(U2Gate(0.4, 0.5), [1])
    qc.append(U3Gate(0.6, 0.7, 0.8), [2])
    qc.append(U1Gate(1.3).control(1), [0, 1])
    qc.append(U2Gate(-0.6, 1.1).control(1), [2, 0])
    qc.append(U3Gate(0.9, -0.2, 0.5).control(2), [0, 1, 2])
    qc.append(U3Gate(-1.2, 0.35, 2.1).control(1), [1, 0])
    return qc


def controlled_params_n3():
    theta, phi = Parameter("theta"), Parameter("phi")
    qc = QuantumCircuit(3)
    qc.ry(0.4, 0)
    qc.h(1)
    qc.ry(-0.9, 2)
    qc.cry(theta, 0, 1)
    qc.crz(2 * theta - phi, 1, 2)
    qc.cu(theta, phi, 0.3, theta / 2, 2, 0)
    qc.crx(phi, 2, 1)
    return qc


def grover_mcphase_raw(qc):
    """`qc` in Q-Core's basis plus MCPhaseGate, exported as Qiskit writes it: each
    multi-controlled phase becomes a `gate mcphase…` definition and its call."""
    lam = Parameter("λ")
    target = Target.from_configuration(
        basis_gates=QCORE_BASIS + ["mcphase"],
        num_qubits=qc.num_qubits,
        custom_name_mapping={"mcphase": MCPhaseGate(lam, qc.num_qubits - 1)},
    )
    return transpile(qc, target=target, optimization_level=0, seed_transpiler=1)


def m3_controlled_cases():
    """(name, circuit, parameter values in qasm3.dumps declaration order or None,
    text that must be in Qiskit's output). Built on demand: Qiskit numbers anonymous
    gate definitions globally, so building them at import would rename the gates in
    the fixtures written before this one."""
    return [
        ("mcphase_n5", mcphase_n5(), None, "gate mcphase"),
        ("mcphase_params_n4", mcphase_params_n4(), [0.83, -0.29], "gate mcphase"),
        ("controlled_std_n4", controlled_std_n4(), None, "cswap "),
        ("controlled_params_n3", controlled_params_n3(), [-1.21, 0.37], "cu("),
        ("controlled_u_gates_n3", controlled_u_gates_n3(), None, "u3("),
        ("grover_n4_m3_12_k2_mcphase", grover_mcphase_raw(grover(4, [3, 12], 2)), None, "gate mcphase"),
        ("grover_n5_m1_7_30_k1_mcphase", grover_mcphase_raw(grover(5, [1, 7, 30], 1)), None, "gate mcphase"),
    ]


def write_m3_controlled():
    cases = []
    for name, qc, values, needle in m3_controlled_cases():
        text = qasm3.dumps(qc)
        assert needle in text and "ctrl @" not in text, (name, text)
        case = {"name": name, "num_qubits": qc.num_qubits, "qasm": text, "compare": "global_phase"}
        if values is not None:
            assert len(values) == qc.num_parameters, name
            case["params"] = values
            qc = qc.assign_parameters(values)
        case["amplitudes"] = [[float(a.real), float(a.imag)] for a in statevector(qc)]
        cases.append(case)
    OUT_M3_CONTROLLED.write_text(json.dumps({"generator": GENERATOR, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} QASM controlled-gate cases to {OUT_M3_CONTROLLED}")


# ---------------------------------------------------------------- M5: noise

ONE_QUBIT_GATES = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "p"]
TWO_QUBIT_GATES = ["cx", "cz", "swap", "cp"]


def noise_model(spec):
    """Qiskit's own noise model for a fixture spec (Q-Core rebuilds it from the spec)."""
    from qiskit_aer.noise import (NoiseModel, ReadoutError, amplitude_damping_error,
                                  depolarizing_error, pauli_error, phase_damping_error,
                                  thermal_relaxation_error)

    def channel(entry, n):
        if "depolarizing" in entry:
            return depolarizing_error(entry["depolarizing"], n)
        if "amplitude_damping" in entry:
            return amplitude_damping_error(entry["amplitude_damping"])
        if "phase_damping" in entry:
            return phase_damping_error(entry["phase_damping"])
        if "thermal_relaxation" in entry:
            return thermal_relaxation_error(*entry["thermal_relaxation"])
        terms = list(entry["pauli"].items())
        return pauli_error(terms + [("I" * n, 1.0 - sum(p for _, p in terms))])

    nm = NoiseModel()
    if "one_qubit" in spec:
        nm.add_all_qubit_quantum_error(channel(spec["one_qubit"], 1), ONE_QUBIT_GATES)
    if "two_qubit" in spec:
        nm.add_all_qubit_quantum_error(channel(spec["two_qubit"], 2), TWO_QUBIT_GATES)
    if "readout" in spec:
        p1_given_0, p0_given_1 = spec["readout"]
        nm.add_all_qubit_readout_error(
            ReadoutError([[1 - p1_given_0, p1_given_0], [p0_given_1, 1 - p0_given_1]]))
    return nm


def noisy_probabilities(qc, spec, nm=None):
    """Exact outcome distribution of `qc` + measure_all under `spec` (or the Aer model
    `nm` built from it): the density-matrix diagonal after the noisy gates, then each
    qubit's readout confusion."""
    import numpy as np

    sim = AerSimulator(method="density_matrix", noise_model=nm if nm is not None else noise_model(spec))
    dm_circuit = qc.copy()
    dm_circuit.save_density_matrix()
    rho = np.asarray(sim.run(dm_circuit).result().data()["density_matrix"])
    return read_out(np.real(np.diag(rho)), spec, qc.num_qubits)


def read_out(probs, spec, n):
    """`probs` over basis states after each qubit's readout confusion, as the fixture's
    {bitstring: probability} (zeros left out)."""
    import numpy as np

    if "readout" in spec or "qubit_readout" in spec:
        conf = confusions(spec, n)
        out = np.zeros_like(probs)
        for true in range(2**n):
            for read in range(2**n):
                w = 1.0
                for q in range(n):
                    w *= conf[q][(true >> q) & 1][(read >> q) & 1]
                out[read] += probs[true] * w
        probs = out
    return {format(i, f"0{n}b"): float(p) for i, p in enumerate(probs) if p > 1e-15}


def random_n4():
    return random_circuit(4, 6, max_operands=2, seed=5)


def prepare_excited():
    """Three qubits driven towards |1⟩ and rotated, so decay shows in every outcome."""
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.x(1)
    qc.ry(0.9, 2)
    qc.x(0)
    qc.x(0)
    qc.h(1)
    qc.h(1)
    qc.cx(2, 0)
    return qc


# (name, circuit, noise spec)
M5_CASES = [
    ("bell_depolarizing", ghz(2), {"one_qubit": {"depolarizing": 0.05}, "two_qubit": {"depolarizing": 0.1}}),
    ("ghz3_pauli_readout", ghz(3), {"one_qubit": {"pauli": {"X": 0.02, "Y": 0.03, "Z": 0.05}},
                                    "readout": [0.02, 0.05]}),
    ("ghz3_two_qubit_pauli", ghz(3), {"two_qubit": {"pauli": {"XI": 0.04, "ZX": 0.03, "YY": 0.02}}}),
    ("random_n4_all", random_n4(), {"one_qubit": {"depolarizing": 0.01}, "two_qubit": {"depolarizing": 0.03},
                                    "readout": [0.01, 0.02]}),
    ("qft3_readout_only", qft_after(3, prepare_basis(5)), {"readout": [0.03, 0.06]}),
    ("excited_amplitude_damping", prepare_excited(), {"one_qubit": {"amplitude_damping": 0.15}}),
    ("ghz3_thermal_t2_below_t1", ghz(3), {"one_qubit": {"thermal_relaxation": [50.0, 30.0, 5.0]},
                                          "two_qubit": {"depolarizing": 0.02}, "readout": [0.01, 0.03]}),
    ("random_n4_thermal_t2_above_t1", random_n4(), {"one_qubit": {"thermal_relaxation": [20.0, 35.0, 4.0]}}),
    ("qft3_phase_damping", qft_after(3, prepare_basis(3)), {"one_qubit": {"phase_damping": 0.2}}),
]


def write_m5():
    cases = []
    for name, qc, spec in M5_CASES:
        tqc = to_qcore_basis(qc)
        measured = tqc.copy()
        measured.measure_all()
        cases.append({"name": name, "num_qubits": tqc.num_qubits, "qasm": qasm3.dumps(measured),
                      "noise": spec, "probabilities": noisy_probabilities(tqc, spec)})
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix') with qiskit_aer.noise, "
                                        "readout confusion applied to the diagonal")
    OUT_M5.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} noise cases to {OUT_M5}")


# ---------------------------------------------------------------- M6: stabilizer

CLIFFORD_BASIS = ["h", "s", "sdg", "x", "y", "z", "cx", "cz", "swap"]


def write_m6():
    import numpy as np
    from qiskit.quantum_info import Pauli, StabilizerState, random_clifford

    rng = np.random.default_rng(6)
    cases = []
    for n, seed in ((5, 1), (20, 2), (60, 3)):
        qc = transpile(random_clifford(n, seed=seed).to_circuit(), basis_gates=CLIFFORD_BASIS,
                       optimization_level=0)
        state = StabilizerState(qc)
        # The stabilizer generators (value ±1), their pairwise products (±1) and random
        # Pauli strings (almost always 0).
        signed = state.clifford.to_labels(mode="S")
        paulis = [Pauli(label) for label in signed]
        labels = [p.to_label().lstrip("-") for p in paulis]
        for i in range(0, n - 1, 2):
            labels.append(paulis[i].compose(paulis[i + 1]).to_label().lstrip("-i"))
        labels += ["".join(rng.choice(list("IXYZ"), n)) for _ in range(20)]
        values = []
        for label in labels:
            value = state.expectation_value(Pauli(label))
            values.append([label, int(round(float(np.real(value))))])
        cases.append({"name": f"random_clifford_n{n}_s{seed}", "num_qubits": n,
                      "qasm": qasm3.dumps(qc), "paulis": values})
    generator = dict(GENERATOR, method="qiskit.quantum_info.StabilizerState of "
                                        "random_clifford(...).to_circuit(), transpiled to Clifford gates")
    OUT_M6.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} stabilizer cases to {OUT_M6}")


# ---------------------------------------------------------------- M7: MPS


def ising_chain(n, steps, dt=0.1):
    qc = QuantumCircuit(n)
    for _ in range(steps):
        for q in range(n - 1):
            qc.rzz(2 * dt, q, q + 1)
        for q in range(n):
            qc.rx(2 * dt, q)
    return qc


def brickwork(n, depth, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for layer in range(depth):
        for q in range(n):
            qc.ry(float(rng.uniform(0, math.pi)), q)
            qc.rz(float(rng.uniform(0, math.pi)), q)
        for q in range(layer % 2, n - 1, 2):
            qc.cz(q, q + 1)
    return qc


def qaoa_ring(n, gammas, betas):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        for q in range(n):
            qc.rzz(gamma, q, (q + 1) % n)  # the edge (n-1, 0) spans the whole chain
        qc.rx(2 * beta, range(n))
    return qc


def qft_block_with_distant_phases(n):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(0.2 + 0.07 * q, q)
    qc.append(QFTGate(6), range(9, 15))
    for q in range(0, n - 5, 3):
        qc.cp(0.3 + 0.1 * q, q, q + 5)
        qc.cx(q + 4, q)
    qc.swap(1, n - 2)
    return qc


def mps_labels(n, rng):
    labels = []
    for q in (0, n // 2, n - 1):
        labels.append("".join("Z" if k == q else "I" for k in reversed(range(n))))
        labels.append("".join("X" if k == q else "I" for k in reversed(range(n))))
    for q in (0, n // 3, n - 2):
        labels.append("".join("Z" if k in (q, q + 1) else "I" for k in reversed(range(n))))
    labels.append("".join("Y" if k in (1, n - 2) else "I" for k in reversed(range(n))))
    for _ in range(4):
        start = int(rng.integers(0, n - 5))
        chars = ["I"] * n
        for k in range(start, start + 5):
            chars[n - 1 - k] = str(rng.choice(list("XYZ")))
        labels.append("".join(chars))
    return labels


def write_m7():
    import numpy as np
    from qiskit.quantum_info import Pauli

    rng = np.random.default_rng(7)
    circuits = [
        ("ising_chain_n40_s8", ising_chain(40, 8)),
        ("brickwork_n48_d6", brickwork(48, 6, seed=48)),
        ("qaoa_ring_n32_p2", qaoa_ring(32, [0.7, 0.4], [0.3, 0.55])),
        ("qft_block_distant_phases_n24", qft_block_with_distant_phases(24)),
    ]
    sim = AerSimulator(method="matrix_product_state")
    cases = []
    for name, qc in circuits:
        tqc = to_qcore_basis(qc)
        labels = mps_labels(tqc.num_qubits, rng)
        ref = tqc.copy()
        for i, label in enumerate(labels):
            ref.save_expectation_value(Pauli(label), list(range(tqc.num_qubits)), label=f"e{i}")
        data = sim.run(ref).result().data()
        values = [[label, float(np.real(data[f"e{i}"]))] for i, label in enumerate(labels)]
        cases.append({"name": name, "num_qubits": tqc.num_qubits, "qasm": qasm3.dumps(tqc),
                      "paulis": values})
    generator = dict(GENERATOR, method="AerSimulator(method='matrix_product_state') with default "
                                        "truncation, circuits transpiled to Q-Core's basis")
    OUT_M7.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} MPS cases to {OUT_M7}")



# ---------------------------------------------------------------- noise rules (#66)


def quantum_error(entry):
    """Qiskit's error for one rule entry (Q-Core rebuilds it from the same entry)."""
    import numpy as np
    from qiskit_aer.noise import (amplitude_damping_error, depolarizing_error, kraus_error,
                                  pauli_error, phase_damping_error, thermal_relaxation_error)

    if "depolarizing" in entry:
        return depolarizing_error(entry["depolarizing"], entry.get("num_qubits", 1))
    if "amplitude_damping" in entry:
        return amplitude_damping_error(entry["amplitude_damping"])
    if "phase_damping" in entry:
        return phase_damping_error(entry["phase_damping"])
    if "thermal_relaxation" in entry:
        t1, t2, time, *p1 = entry["thermal_relaxation"]
        return thermal_relaxation_error(t1, t2, time, excited_state_population=p1[0] if p1 else 0)
    if "kraus2" in entry:
        return kraus_error([np.array([[complex(*z) for z in row] for row in k]) for k in entry["kraus2"]])
    if "product" in entry:
        first, second = entry["product"]
        # `first` on the gate's first qubit (qubit 0 of the error): second ⊗ first.
        return quantum_error(first).expand(quantum_error(second))
    terms = list(entry["pauli"].items())
    n = len(terms[0][0])
    return pauli_error(terms + [("I" * n, 1.0 - sum(p for _, p in terms))])


def error_qubits(entry):
    if "product" in entry or "kraus2" in entry:
        return 2
    if "pauli" in entry:
        return len(next(iter(entry["pauli"])))
    return entry.get("num_qubits", 1)


def gates_of_size(size):
    """The gates a slot or a rule without names covers (Q-Core's rule; Aer always names
    them): every unitary gate of that size, `mcphase` from three qubits on."""
    return {1: ONE_QUBIT_GATES, 2: TWO_QUBIT_GATES}.get(size, ["mcphase"])


def rules_noise_model(spec):
    """Aer's model from the same calls in the same order (M9: Aer's own composition and
    precedence, no emulation): the slots first (Q-Core's slot acts before the rules),
    then every rule, then the all-qubit and per-qubit readout errors."""
    from qiskit_aer.noise import NoiseModel, ReadoutError

    nm = NoiseModel()
    if "one_qubit" in spec:
        nm.add_all_qubit_quantum_error(quantum_error(spec["one_qubit"]), ONE_QUBIT_GATES, warnings=False)
    if "two_qubit" in spec:
        entry = spec["two_qubit"]
        entry = dict(entry, num_qubits=2) if "depolarizing" in entry else entry
        nm.add_all_qubit_quantum_error(quantum_error(entry), TWO_QUBIT_GATES, warnings=False)
    for rule in spec.get("rules", []):
        error = quantum_error(rule["error"])
        names = rule["gates"] or gates_of_size(error_qubits(rule["error"]))
        if rule["qubits"] is None:
            nm.add_all_qubit_quantum_error(error, names, warnings=False)
        else:
            nm.add_quantum_error(error, names, rule["qubits"], warnings=False)
    if "readout" in spec:
        nm.add_all_qubit_readout_error(readout_error(*spec["readout"]), warnings=False)
    for q, p1_given_0, p0_given_1 in spec.get("qubit_readout", []):
        nm.add_readout_error(readout_error(p1_given_0, p0_given_1), [q], warnings=False)
    return nm


def readout_error(p1_given_0, p0_given_1):
    from qiskit_aer.noise import ReadoutError

    return ReadoutError([[1 - p1_given_0, p1_given_0], [p0_given_1, 1 - p0_given_1]])


def confusions(spec, n):
    """Each qubit's readout confusion matrix [true][read]: the last per-qubit error set
    for it (unless ideal, which Aer ignores), else the all-qubit one, else none."""
    import numpy as np

    def matrix(p1_given_0, p0_given_1):
        return np.array([[1 - p1_given_0, p1_given_0], [p0_given_1, 1 - p0_given_1]])

    out = [matrix(*spec["readout"]) if "readout" in spec else np.eye(2) for _ in range(n)]
    for q, p1_given_0, p0_given_1 in spec.get("qubit_readout", []):
        if p1_given_0 or p0_given_1:
            out[q] = matrix(p1_given_0, p0_given_1)
    return out


def correlated_decay(g):
    """|11⟩ → |00⟩ with probability g, as 4×4 Kraus operators in [re, im] pairs."""
    k0 = [[[1.0 if r == c else 0.0, 0.0] for c in range(4)] for r in range(4)]
    k0[3][3] = [math.sqrt(1 - g), 0.0]
    k1 = [[[0.0, 0.0] for _ in range(4)] for _ in range(4)]
    k1[0][3] = [math.sqrt(g), 0.0]
    return [k0, k1]


def mixed_gates_n4():
    """Every gate a rule can name, on four qubits, with distant two-qubit gates."""
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.x(1)
    qc.ry(0.7, 2)
    qc.rx(1.1, 3)
    qc.cx(0, 1)
    qc.s(1)
    qc.cz(1, 3)
    qc.rz(0.4, 2)
    qc.cp(0.9, 2, 0)
    qc.sdg(3)
    qc.swap(3, 0)
    qc.t(2)
    qc.cx(2, 1)
    qc.h(3)
    qc.p(0.3, 0)
    qc.cx(3, 0)
    return qc


def bell_pairs_n4():
    """Bell pairs on (0, 2) and (3, 1): the cx gates act on distant qubits."""
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 2)
    qc.h(3)
    qc.cx(3, 1)
    qc.ry(0.6, 1)
    return qc


# (name, circuit, noise spec)
NOISE_RULES_CASES = [
    ("per_qubit_and_per_gate_pauli", mixed_gates_n4(), {
        "one_qubit": {"depolarizing": 0.02},
        "two_qubit": {"depolarizing": 0.04},
        "rules": [
            {"gates": ["h"], "qubits": [0], "error": {"depolarizing": 0.3}},
            {"gates": ["rz", "ry"], "qubits": None, "error": {"pauli": {"X": 0.1}}},
            {"gates": ["cx"], "qubits": [2, 1], "error": {"pauli": {"XI": 0.15, "ZY": 0.05}}},
            {"gates": [], "qubits": [3, 0], "error": {"pauli": {"IX": 0.2}}},
        ],
        "readout": [0.02, 0.04]}),
    ("per_gate_kraus_and_pauli", mixed_gates_n4(), {
        "two_qubit": {"pauli": {"XX": 0.03, "ZI": 0.02}},
        "rules": [
            {"gates": ["x", "h", "rx"], "qubits": None, "error": {"amplitude_damping": 0.15}},
            {"gates": ["s", "sdg", "t"], "qubits": None, "error": {"phase_damping": 0.3}},
            {"gates": [], "qubits": [2], "error": {"thermal_relaxation": [30.0, 20.0, 4.0, 0.1]}},
        ]}),
    ("two_qubit_kraus_correlated_decay", bell_pairs_n4(), {
        "rules": [
            {"gates": ["cx"], "qubits": None, "error": {"kraus2": correlated_decay(0.25)}},
            {"gates": ["cx"], "qubits": [3, 1], "error": {"kraus2": correlated_decay(0.6)}},
        ],
        "readout": [0.01, 0.03]}),
    ("thermal_products_on_two_qubit_gates", mixed_gates_n4(), {
        "one_qubit": {"thermal_relaxation": [50.0, 40.0, 2.0, 0.05]},
        "rules": [
            {"gates": ["cx", "cz", "cp", "swap"], "qubits": None, "error": {"product": [
                {"thermal_relaxation": [50.0, 40.0, 6.0, 0.05]},
                {"thermal_relaxation": [25.0, 45.0, 6.0, 0.2]}]}},
            {"gates": ["cz"], "qubits": [1, 3], "error": {"product": [
                {"amplitude_damping": 0.3}, {"phase_damping": 0.5}]}},
        ]}),
    ("excited_population", prepare_excited(), {
        "one_qubit": {"thermal_relaxation": [20.0, 15.0, 6.0, 0.3]},
        "readout": [0.02, 0.01]}),
]


def write_noise_rules():
    cases = []
    for name, qc, spec in NOISE_RULES_CASES:
        tqc = to_qcore_basis(qc)
        measured = tqc.copy()
        measured.measure_all()
        nm = rules_noise_model(spec)
        cases.append({"name": name, "num_qubits": tqc.num_qubits, "qasm": qasm3.dumps(measured),
                      "noise": spec, "probabilities": noisy_probabilities(tqc, spec, nm)})
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix') with qiskit_aer.noise "
                                        "add_quantum_error / add_all_qubit_quantum_error, circuits in "
                                        "Q-Core's basis")
    OUT_NOISE_RULES.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} noise-rule cases to {OUT_NOISE_RULES}")
# ---------------------------------------------------------------- M8: density matrix


def resets_n3():
    """Mid-circuit resets between entangling gates: Aer applies reset as a channel."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.7, 2)
    qc.reset(1)
    qc.cx(2, 1)
    qc.rx(0.4, 0)
    qc.reset(0)
    qc.h(0)
    qc.cz(0, 2)
    return qc


def density_matrix_labels(n, rng):
    """Every Pauli string up to 3 qubits; 40 random ones (none all-identity) above."""
    letters = "IXYZ"
    if n <= 3:
        return ["".join(letters[(k >> (2 * q)) & 3] for q in reversed(range(n))) for k in range(4**n)]
    out = []
    while len(out) < 40:
        label = "".join(rng.choice(list(letters), size=n))
        if set(label) != {"I"} and label not in out:
            out.append(label)
    return out


def write_m8():
    import numpy as np
    from qiskit.quantum_info import Pauli

    rng = np.random.default_rng(8)
    sources = [(name, qc, spec, None) for name, qc, spec in M5_CASES]
    sources += [(name, qc, spec, rules_noise_model(spec)) for name, qc, spec in NOISE_RULES_CASES]
    sources.append(("resets_n3_thermal", resets_n3(),
                    {"one_qubit": {"thermal_relaxation": [30.0, 20.0, 3.0]},
                     "two_qubit": {"depolarizing": 0.05}, "readout": [0.02, 0.03]}, None))
    cases = []
    for name, qc, spec, nm in sources:
        tqc = to_qcore_basis(qc)
        model = nm if nm is not None else noise_model(spec)
        dm_circuit = tqc.copy()
        dm_circuit.save_density_matrix()
        sim = AerSimulator(method="density_matrix", noise_model=model)
        rho = np.asarray(sim.run(dm_circuit).result().data()["density_matrix"])
        n = tqc.num_qubits
        expectations = [{"label": label, "value": float(np.real(np.trace(rho @ Pauli(label).to_matrix())))}
                        for label in density_matrix_labels(n, rng)]
        cases.append({"name": name, "num_qubits": n, "qasm": qasm3.dumps(tqc), "noise": spec,
                      "density_matrix": [[float(z.real), float(z.imag)] for z in rho.reshape(-1)],
                      "probabilities": noisy_probabilities(tqc, spec, model),
                      "expectations": expectations})
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix') with save_density_matrix; "
                                        "density_matrix row-major as [re, im] pairs; probabilities with "
                                        "the readout confusion; expectations Tr(rho P)")
    OUT_M8.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} density-matrix cases to {OUT_M8}")


# ---------------------------------------------------------------- M9: noise parity
#
# Each case is a Q-Core noise spec replayed on Aer by `rules_noise_model` (the same
# calls in the same order), so composition, precedence, errors on `measure`/`reset`,
# per-qubit readout, `mcphase` errors and ideal errors are Aer's own. The probes behind
# the "Aer's semantics, as measured" table of docs/noise-parity.md are cases here.

M9_SHOTS = 200_000


def composition_n2():
    """Two `x` gates per qubit around superpositions: the order of a chain shows."""
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.ry(0.8, 1)
    qc.x(1)
    qc.h(0)
    qc.x(0)
    qc.cx(0, 1)
    return qc


def measured(qc):
    """`qc` with every qubit measured into the clbit of the same index."""
    out = QuantumCircuit(qc.num_qubits, qc.num_qubits)
    out.compose(qc, inplace=True)
    out.measure(range(qc.num_qubits), range(qc.num_qubits))
    return out


def mcphase_n3(labelled):
    """Phases on three qubits in both qubit orders. With `labelled`, each is a
    UnitaryGate labelled `mcphase` (Aer's density_matrix method rejects MCPhaseGate but
    applies noise named `mcphase` to the label); otherwise MCPhaseGate itself."""
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator

    def mcp(qc, lam, qubits):
        gate = MCPhaseGate(lam, 2)
        if labelled:
            gate = UnitaryGate(Operator(gate).data, label="mcphase")
        qc.append(gate, qubits)

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.x(2)
    qc.ry(0.7, 0)
    mcp(qc, 0.9, [0, 1, 2])
    qc.h(2)
    mcp(qc, -1.3, [2, 1, 0])
    qc.h(1)
    return qc


MCPHASE_N3_QASM = """OPENQASM 3.0;
include "stdgates.inc";
bit[3] c;
qubit[3] q;
h q[0];
h q[1];
x q[2];
ry(0.7) q[0];
ctrl(2) @ p(0.9) q[0], q[1], q[2];
h q[2];
ctrl(2) @ p(-1.3) q[2], q[1], q[0];
h q[1];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
"""


def measure_twice_and_reset():
    """Deterministic errors: X before each measurement of qubit 0 (measured twice), X
    after the reset of qubit 1."""
    qc = QuantumCircuit(2, 3)
    qc.x(0)
    qc.measure(0, 0)
    qc.measure(0, 1)
    qc.reset(1)
    qc.measure(1, 2)
    return qc


DAMP_X = {"amplitude_damping": 0.4}
FLIP_X = {"pauli": {"X": 0.3}}

# (name, circuit without measurements, noise spec); each runs with every qubit measured.
M9_CASES = [
    ("compose_damping_then_flip", composition_n2(), {
        "rules": [{"gates": ["x"], "qubits": None, "error": DAMP_X},
                  {"gates": ["x"], "qubits": None, "error": FLIP_X}]}),
    ("compose_flip_then_damping", composition_n2(), {
        "rules": [{"gates": ["x"], "qubits": None, "error": FLIP_X},
                  {"gates": ["x"], "qubits": None, "error": DAMP_X}]}),
    ("slot_then_rules_without_qubits", mixed_gates_n4(), {
        "one_qubit": {"thermal_relaxation": [40.0, 30.0, 3.0]},
        "two_qubit": {"depolarizing": 0.03},
        "rules": [
            {"gates": ["rz", "ry"], "qubits": None, "error": {"depolarizing": 0.05}},
            {"gates": ["cx"], "qubits": None, "error": {"pauli": {"XI": 0.1, "ZZ": 0.05}}},
            {"gates": [], "qubits": None, "error": {"phase_damping": 0.1}},
        ]}),
    ("qubit_chains_replace_the_default_chain", mixed_gates_n4(), {
        "one_qubit": {"depolarizing": 0.02},
        "two_qubit": {"depolarizing": 0.04},
        "rules": [
            {"gates": ["h"], "qubits": None, "error": {"pauli": {"Z": 0.2}}},
            {"gates": ["h"], "qubits": [0], "error": {"amplitude_damping": 0.3}},
            {"gates": ["h"], "qubits": [0], "error": {"pauli": {"X": 0.1}}},
            {"gates": ["cx"], "qubits": [2, 1], "error": {"product": [
                {"thermal_relaxation": [50.0, 40.0, 6.0, 0.05]}, {"amplitude_damping": 0.2}]}},
            {"gates": ["cx"], "qubits": [2, 1], "error": {"pauli": {"XZ": 0.1}}},
        ]}),
    ("errors_before_measurements", ghz(3), {
        "one_qubit": {"depolarizing": 0.01},
        "rules": [
            {"gates": ["measure"], "qubits": None, "error": {"thermal_relaxation": [40.0, 30.0, 8.0, 0.05]}},
            {"gates": ["measure"], "qubits": None, "error": {"pauli": {"X": 0.03}}},
        ],
        "readout": [0.01, 0.02]}),
    ("errors_after_resets", resets_n3(), {
        "one_qubit": {"amplitude_damping": 0.05},
        "rules": [
            {"gates": ["reset"], "qubits": None, "error": {"pauli": {"X": 0.15}}},
            {"gates": ["reset"], "qubits": None, "error": {"thermal_relaxation": [30.0, 20.0, 2.0, 0.3]}},
        ]}),
    ("per_qubit_readout", random_n4(), {
        "one_qubit": {"depolarizing": 0.01},
        "readout": [0.02, 0.05],
        "qubit_readout": [[1, 0.1, 0.2], [2, 0.3, 0.0], [1, 0.15, 0.05]]}),
    ("mcphase_three_qubit_pauli", None, {
        "one_qubit": {"depolarizing": 0.02},
        "two_qubit": {"depolarizing": 0.03},
        "rules": [
            {"gates": ["mcphase"], "qubits": None, "error": {"pauli": {"XYZ": 0.1, "ZZI": 0.05}}},
            {"gates": [], "qubits": None, "error": {"depolarizing": 0.08, "num_qubits": 3}},
            {"gates": ["mcphase"], "qubits": [0, 1, 2], "error": {"pauli": {"IXI": 0.2}}},
        ]}),
    ("ideal_rules_are_ignored", composition_n2(), {
        "rules": [
            {"gates": ["h"], "qubits": None, "error": {"pauli": {"Z": 0.2}}},
            {"gates": ["h"], "qubits": [0], "error": {"depolarizing": 0.0}},
            {"gates": ["x"], "qubits": None, "error": {"pauli": {"Y": 0.1}}},
            {"gates": ["x"], "qubits": [1], "error": {"amplitude_damping": 0.0}},
        ],
        "readout": [0.02, 0.03],
        "qubit_readout": [[0, 0.0, 0.0]]}),
]


def m9_probabilities(qc, spec, nm):
    """Exact distribution of `measured(qc)` under the Aer model `nm`: Aer's density
    matrix before the measurements, the errors on `measure` (all-qubit rules only,
    composed with Aer's own QuantumError.compose in the order added) on each qubit,
    then the readout confusions."""
    import numpy as np
    from qiskit.quantum_info import DensityMatrix

    dm_circuit = qc.copy()
    dm_circuit.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    rho = np.asarray(sim.run(dm_circuit).result().data()["density_matrix"])
    chain = None
    for rule in spec.get("rules", []):
        if "measure" in rule["gates"]:
            assert rule["qubits"] is None, "fixture measure errors are all-qubit"
            error = quantum_error(rule["error"])
            chain = error if chain is None else chain.compose(error)
    if chain is not None:
        state = DensityMatrix(rho)
        for q in range(qc.num_qubits):
            state = state.evolve(chain.to_quantumchannel(), qargs=[q])
        rho = state.data
    return read_out(np.real(np.diag(rho)), spec, qc.num_qubits)


def check_against_aer_counts(name, circuit, nm, probabilities, method="density_matrix"):
    """The exact distribution agrees with Aer's own sampled counts (5σ, M9_SHOTS): Aer
    places the errors itself, so this checks the composition and placement above."""
    counts = AerSimulator(method=method, noise_model=nm).run(
        circuit, shots=M9_SHOTS, seed_simulator=9).result().get_counts()
    for bits in set(counts) | set(probabilities):
        p = probabilities.get(bits, 0.0)
        f = counts.get(bits, 0) / M9_SHOTS
        sigma = math.sqrt(max(p * (1 - p), 1e-12) / M9_SHOTS)
        assert abs(f - p) <= 5 * sigma + 1e-9, f"{name}: {bits} Aer {f} vs exact {p}"


def correlated_readout_probe():
    """Aer applies a two-qubit readout error only to a measure instruction on exactly
    those qubits; Qiskit's measure([0, 1], [0, 1]) emits one instruction per qubit, so
    a deterministic 00 → 11 error never applies."""
    from qiskit_aer.noise import NoiseModel, ReadoutError

    nm = NoiseModel()
    nm.add_readout_error(ReadoutError([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]), [0, 1])
    qc = QuantumCircuit(2, 2)
    qc.measure([0, 1], [0, 1])
    counts = AerSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=64, seed_simulator=1).result().get_counts()
    return {"name": "correlated_readout_on_one_qubit_measurements",
            "description": "ReadoutError 00->11 on qubits [0, 1], measure([0, 1], [0, 1])",
            "counts": dict(counts), "applied": counts.get("11", 0) > 0}


def write_m9():
    cases = []
    for name, qc, spec in M9_CASES:
        nm = rules_noise_model(spec)
        if qc is None:
            aer_qc = mcphase_n3(labelled=True)
            qasm = MCPHASE_N3_QASM
            probabilities = m9_probabilities(aer_qc, spec, nm)
            # The label route equals Aer's statevector method on MCPhaseGate itself.
            check_against_aer_counts(name, measured(mcphase_n3(labelled=False)), nm, probabilities,
                                     method="statevector")
        else:
            aer_qc = to_qcore_basis(qc)
            qasm = qasm3.dumps(measured(aer_qc))
            probabilities = m9_probabilities(aer_qc, spec, nm)
        check_against_aer_counts(name, measured(aer_qc), nm, probabilities)
        cases.append({"name": name, "num_qubits": aer_qc.num_qubits, "qasm": qasm, "noise": spec,
                      "measure_errors": any("measure" in r["gates"] for r in spec.get("rules", [])),
                      "probabilities": probabilities})
    # Deterministic errors on a qubit measured twice and on a reset: Aer's counts.
    spec = {"rules": [{"gates": ["measure"], "qubits": None, "error": {"pauli": {"X": 1.0}}},
                      {"gates": ["reset"], "qubits": None, "error": {"pauli": {"X": 1.0}}}]}
    qc = measure_twice_and_reset()
    counts = AerSimulator(method="density_matrix", noise_model=rules_noise_model(spec)).run(
        qc, shots=256, seed_simulator=2).result().get_counts()
    assert len(counts) == 1, counts
    cases.append({"name": "measure_twice_and_reset_deterministic", "num_qubits": qc.num_qubits,
                  "qasm": qasm3.dumps(qc), "noise": spec, "measure_errors": True,
                  "probabilities": {bits: 1.0 for bits in counts}})
    probe = correlated_readout_probe()
    assert not probe["applied"], probe
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix') with the spec's calls "
                                        "replayed on qiskit_aer.noise.NoiseModel in order; errors on "
                                        "measure composed with QuantumError.compose and applied before "
                                        "the diagonal; readout confusion per qubit; every case also "
                                        f"checked against Aer's sampled counts ({M9_SHOTS} shots, 5σ)")
    OUT_M9.write_text(json.dumps({"generator": generator, "cases": cases, "aer_probes": [probe]},
                                 indent=1) + "\n")
    print(f"wrote {len(cases)} noise-parity cases to {OUT_M9}")


# ---------------------------------------------------------------- delay and idle noise


def delay_mix_n2():
    """Superpositions and populations that relaxation and dephasing both change, with
    delays in four units and one of length zero."""
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.h(1)
    qc.delay(1, 0, unit="us")
    qc.delay(400, 1, unit="ns")
    qc.ry(0.7, 0)
    qc.cx(1, 0)
    qc.delay(0.0003, 1, unit="ms")
    qc.delay(0, 0, unit="ns")
    qc.h(1)
    qc.delay(2e-7, 0, unit="s")
    return qc


def delay_dt_n3():
    """Delays measured in samples (`dt`), on three qubits with different relaxation."""
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    qc.ry(1.1, 2)
    qc.delay(500, 0)
    qc.delay(250, 1)
    qc.delay(800, 2)
    qc.cx(1, 2)
    qc.delay(300, 2)
    qc.h(1)
    return qc


def delay_clifford_n3():
    """A Clifford circuit (stabilizer-ready) with delays carrying Pauli errors."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.delay(100, 0, unit="ns")
    qc.delay(100, 1, unit="ns")
    qc.s(2)
    qc.delay(50, 2, unit="ns")
    qc.cx(1, 2)
    qc.delay(0, 1, unit="ns")
    return qc


def relaxation_lists(spec, n):
    """Per-qubit (T1, T2, p1) for RelaxationNoisePass: Q-Core's calls replayed in order,
    the last call covering a qubit winning; uncovered qubits get T1 = T2 = ∞, which the
    pass skips."""
    t1s, t2s, p1s = [math.inf] * n, [math.inf] * n, [0.0] * n
    for call in spec.get("delay_relaxation", []):
        for q in call["qubits"] if call["qubits"] is not None else range(n):
            t1s[q], t2s[q], p1s[q] = call["t1"], call["t2"], call["excited_state_population"]
    return t1s, t2s, p1s


def relaxation_pass(spec, n):
    from qiskit.circuit import Delay
    from qiskit_aer.noise.passes import RelaxationNoisePass

    t1s, t2s, p1s = relaxation_lists(spec, n)
    return RelaxationNoisePass(t1s, t2s, dt=spec.get("dt"), op_types=[Delay],
                               excited_state_populations=p1s)


def delay_cases():
    """(name, circuit, spec): `rules` as in M9 (errors named `delay` included),
    `delay_relaxation` as NoiseModel::with_delay_relaxation calls in order, `dt` in
    seconds. Built when called, not at import: Qiskit numbers custom gates by a global
    counter, and circuits made earlier would rename the gates in other fixtures."""
    return [
        ("relaxation_on_every_qubit", delay_mix_n2(),
         {"delay_relaxation": [{"t1": 2e-6, "t2": 1.5e-6, "excited_state_population": 0.0,
                                "qubits": None}]}),
        ("relaxation_per_qubit_in_dt", delay_dt_n3(),
         {"dt": 2e-9,
          "delay_relaxation": [{"t1": 4e-6, "t2": 3e-6, "excited_state_population": 0.0, "qubits": None},
                               {"t1": 1e-6, "t2": 1.8e-6, "excited_state_population": 0.1, "qubits": [1]},
                               {"t1": 3e-6, "t2": 0.9e-6, "excited_state_population": 0.0, "qubits": [0, 2]}],
          "readout": [0.02, 0.03]}),
        ("named_errors_then_relaxation", delay_mix_n2(),
         {"rules": [{"gates": ["delay"], "qubits": None, "error": {"pauli": {"X": 0.2}}},
                    {"gates": ["delay"], "qubits": None, "error": {"amplitude_damping": 0.1}},
                    {"gates": ["delay"], "qubits": [1], "error": {"pauli": {"Z": 0.3, "Y": 0.05}}},
                    {"gates": ["x", "h"], "qubits": None, "error": {"depolarizing": 0.02}}],
          "delay_relaxation": [{"t1": 2e-6, "t2": 3e-6, "excited_state_population": 0.05,
                                "qubits": [0]}]}),
        ("pauli_errors_on_delay_clifford", delay_clifford_n3(),
         {"rules": [{"gates": ["delay"], "qubits": None, "error": {"pauli": {"X": 0.1, "Z": 0.15}}},
                    {"gates": ["delay"], "qubits": [2], "error": {"depolarizing": 0.3}}]}),
        ("gate_errors_add_no_idle_noise", delay_mix_n2(),
         {"one_qubit": {"pauli": {"X": 0.05, "Z": 0.03}},
          "rules": [{"gates": [], "qubits": None, "error": {"amplitude_damping": 0.07}}]}),
    ]


def without_delays(qc):
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name != "delay":
            out.append(inst)
    return out


def write_delay():
    cases = []
    for name, qc, spec in delay_cases():
        n = qc.num_qubits
        nm = rules_noise_model(spec)
        with_pass = relaxation_pass(spec, n)(qc) if "delay_relaxation" in spec else qc
        probabilities = m9_probabilities(with_pass, spec, nm)
        # Aer's own route: the pass installed on the model, as NoiseModel.from_backend
        # does, and applied by AerSimulator.run.
        installed = rules_noise_model(spec)
        if "delay_relaxation" in spec:
            installed._custom_noise_passes.append(relaxation_pass(spec, n))
        check_against_aer_counts(name, measured(qc), installed, probabilities)
        if not any("delay" in r["gates"] for r in spec.get("rules", [])) and "delay_relaxation" not in spec:
            # Aer inserts no idle error: the delays change nothing.
            plain = m9_probabilities(without_delays(qc), spec, nm)
            assert plain.keys() == probabilities.keys(), name
            assert all(abs(plain[k] - probabilities[k]) < 1e-12 for k in plain), name
        cases.append({"name": name, "num_qubits": n, "qasm": qasm3.dumps(measured(qc)),
                      "noise": spec, "measure_errors": False, "probabilities": probabilities})
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix'): the spec's `rules` "
                                        "replayed on qiskit_aer.noise.NoiseModel in order; "
                                        "`delay_relaxation` as RelaxationNoisePass(t1s, t2s, dt, "
                                        "op_types=[Delay], excited_state_populations) applied to the "
                                        "circuit, per-qubit values from the calls in order (last wins); "
                                        "readout confusion per qubit; every case also checked against "
                                        f"Aer's sampled counts with the pass in _custom_noise_passes "
                                        f"({M9_SHOTS} shots, 5σ)")
    OUT_DELAY.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} delay-noise cases to {OUT_DELAY}")


# ---------------------------------------------------------------- shot-based estimator


def qubit_wise_groups(terms):
    """Q-Core's grouping (crates/qcore-rt/src/estimate.rs): identity terms add a
    constant; every other term joins the first group whose letters agree with it on
    every qubit both act on, in term order. Labels are Qiskit's (qubit 0 rightmost)."""
    constant, groups = 0.0, []  # group: (letters {qubit: letter}, [(label, coeff)])
    for label, coeff in terms:
        letters = {q: ch for q, ch in enumerate(reversed(label)) if ch != "I"}
        if not letters:
            constant += coeff
            continue
        for g_letters, members in groups:
            if all(g_letters.get(q, ch) == ch for q, ch in letters.items()):
                g_letters.update(letters)
                members.append((label, coeff))
                break
        else:
            groups.append((dict(letters), [(label, coeff)]))
    return constant, groups


def group_moments(tqc, letters, members, spec):
    """Exact mean and per-shot variance of one group's shot value under `spec`: the
    basis change is appended as noisy gates, and readout errors apply to every bit."""
    qc = tqc.copy()
    for q in sorted(letters):
        if letters[q] == "Y":
            qc.sdg(q)
        if letters[q] in "XY":
            qc.h(q)
    probs = noisy_probabilities(qc, spec)
    mean = second = 0.0
    for bits, p in probs.items():
        value = 0.0
        for label, coeff in members:
            parity = sum(int(bits[-1 - q]) for q, ch in enumerate(reversed(label)) if ch != "I")
            value += coeff * (-1) ** parity
        mean += p * value
        second += p * value * value
    return mean, max(second - mean * mean, 0.0)


def tilted_n3():
    qc = QuantumCircuit(3)
    qc.ry(0.7, 0)
    qc.rz(0.4, 0)
    qc.rx(1.1, 1)
    qc.cx(0, 1)
    qc.h(2)
    qc.cp(0.9, 1, 2)
    qc.ry(-0.3, 2)
    return qc


# (name, circuit, [(label, coeff)], noise spec)
ESTIMATOR_CASES = [
    ("random_n4_noiseless", random_n4(),
     [("ZZII", 0.7), ("IXIX", -0.4), ("YIYI", 0.3), ("IIIZ", 1.1), ("IIII", 0.25)], {}),
    ("random_n4_depolarizing_readout", random_n4(),
     [("ZZII", 0.7), ("IXIX", -0.4), ("YIYI", 0.3), ("IIIZ", 1.1), ("IIII", 0.25)],
     {"one_qubit": {"depolarizing": 0.01}, "two_qubit": {"depolarizing": 0.03}, "readout": [0.01, 0.02]}),
    ("ghz3_thermal_readout", ghz(3), [("XXX", 1.0), ("ZZI", 0.5), ("YYX", -0.8), ("IZZ", 0.5)],
     {"one_qubit": {"thermal_relaxation": [50.0, 30.0, 5.0]}, "two_qubit": {"depolarizing": 0.02},
      "readout": [0.01, 0.03]}),
    ("tilted3_two_qubit_pauli", tilted_n3(), [("XYZ", 0.6), ("ZIX", -1.2), ("IYI", 0.9), ("XII", 0.4)],
     {"one_qubit": {"pauli": {"X": 0.02, "Y": 0.03, "Z": 0.05}},
      "two_qubit": {"pauli": {"XI": 0.04, "ZX": 0.03, "YY": 0.02}}}),
    ("tilted3_amplitude_damping", tilted_n3(), [("ZZZ", 1.0), ("YXI", 0.7), ("IIY", -0.5)],
     {"one_qubit": {"amplitude_damping": 0.1}, "readout": [0.02, 0.05]}),
]


def write_estimator():
    cases = []
    for name, qc, terms, spec in ESTIMATOR_CASES:
        tqc = to_qcore_basis(qc)
        exact = float(Statevector(tqc).expectation_value(SparsePauliOp.from_list(terms)).real)
        constant, groups = qubit_wise_groups(terms)
        moments = [group_moments(tqc, letters, members, spec) for letters, members in groups]
        mean = constant + sum(m for m, _ in moments)
        if not spec:
            assert abs(mean - exact) < 1e-10, (name, mean, exact)
        cases.append({"name": name, "num_qubits": tqc.num_qubits, "qasm": qasm3.dumps(tqc),
                      "terms": [[label, coeff] for label, coeff in terms], "noise": spec,
                      "exact_noiseless": exact, "groups": len(groups), "mean": mean,
                      "group_variances": [v for _, v in moments]})
    generator = dict(GENERATOR, method="AerSimulator(method='density_matrix') with qiskit_aer.noise per "
                                        "measured group; qiskit.quantum_info.Statevector for the noiseless value")
    OUT_ESTIMATOR.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} estimator cases to {OUT_ESTIMATOR}")


# ---------------------------------------------------------------- M11: classical feed-forward
#
# Circuits with `if_test` / `if_else` on measured clbits. Aer's density_matrix method
# samples every mid-circuit measurement, so one run's final state is one outcome path.
# The exact reference is therefore the outcome tree: `outcome_tree` runs every gate
# segment on Aer (set_density_matrix -> gates under the noise model -> save_density_matrix)
# and only projects (P rho P) and resolves the conditions between segments. Each leaf's
# normalised state is then checked against the per-shot density matrices of a plain Aer run
# of the whole circuit, and the leaf probabilities against its sampled counts (5σ).

M11_SHOTS = 20_000


def teleportation(theta, phi):
    """Teleport q0 = Rz(phi) Ry(theta)|0⟩ to q2: Z on c[0], X on c[1], each its own `if`."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(3, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, c[0])
    qc.measure(1, c[1])
    with qc.if_test((c[1], 1)):
        qc.x(2)
    with qc.if_test((c[0], 1)):
        qc.z(2)
    return qc


def repeat_until_success_round():
    """One round: a phase kicked onto an ancilla; outcome 1 (failure) undoes the target's
    rotation, outcome 0 (success) applies a different one, as `if` / `else`."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c)
    qc.ry(1.1, 0)
    qc.h(1)
    qc.cp(0.9, 1, 0)
    qc.h(1)
    qc.measure(1, c[0])
    with qc.if_test((c[0], 1)) as failure:
        qc.rz(-0.45, 0)
        qc.x(0)
    with failure:
        qc.ry(0.3, 0)
        qc.s(0)
    return qc


def bit_flip_code(error):
    """Encode ry(0.8) rz(0.5)|0⟩ on q0..q2, inject `error(qc)`, measure the syndrome of
    (q0,q1) and (q1,q2) on q3/q4 into a 2-bit register, correct on register values."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    qc.ry(0.8, 0)
    qc.rz(0.5, 0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    error(qc)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(1, 4)
    qc.cx(2, 4)
    qc.measure(3, syn[0])
    qc.measure(4, syn[1])
    with qc.if_test((syn, 1)):
        qc.x(0)
    with qc.if_test((syn, 3)):
        qc.x(1)
    with qc.if_test((syn, 2)):
        qc.x(2)
    return qc


def _partial_flip_q1(qc):
    qc.rx(1.2, 1)


def _flip_q0(qc):
    qc.x(0)


def _flip_q2(qc):
    qc.x(2)


M11_NOISE_TELEPORT = {"one_qubit": {"depolarizing": 0.02}, "two_qubit": {"depolarizing": 0.05}}
M11_NOISE_RUS = {"one_qubit": {"amplitude_damping": 0.06},
                 "two_qubit": {"pauli": {"XI": 0.03, "ZZ": 0.02}}}
M11_NOISE_CODE = {"one_qubit": {"depolarizing": 0.01}, "two_qubit": {"depolarizing": 0.03}}

def m11_cases():
    """(name, circuit, noise spec or None); built on demand, so the circuits do not shift
    the global ids Qiskit gives the custom gates of the fixtures written before."""
    return [
        ("teleportation", teleportation(1.1, 0.7), None),
        ("teleportation_depolarizing", teleportation(1.1, 0.7), M11_NOISE_TELEPORT),
        ("rus_round", repeat_until_success_round(), None),
        ("rus_round_damping_pauli", repeat_until_success_round(), M11_NOISE_RUS),
        ("bit_flip_code_partial_flip_q1", bit_flip_code(_partial_flip_q1), None),
        ("bit_flip_code_partial_flip_q1_depolarizing", bit_flip_code(_partial_flip_q1), M11_NOISE_CODE),
        ("bit_flip_code_x_q0", bit_flip_code(_flip_q0), None),
        ("bit_flip_code_x_q0_depolarizing", bit_flip_code(_flip_q0), M11_NOISE_CODE),
        ("bit_flip_code_x_q2", bit_flip_code(_flip_q2), None),
        ("bit_flip_code_x_q2_depolarizing", bit_flip_code(_flip_q2), M11_NOISE_CODE),
        ("teleportation_readout_depolarizing", teleportation(1.1, 0.7),
         dict(M11_NOISE_TELEPORT, readout=[0.08, 0.12])),
    ]


def _condition_holds(condition, cbits, cindex):
    from qiskit import ClassicalRegister

    target, value = condition
    if isinstance(target, ClassicalRegister):
        return sum(cbits[cindex[b]] << k for k, b in enumerate(target)) == value
    return cbits[cindex[target]] == value


def outcome_tree(qc, nm):
    """Every outcome path of `qc` as {bitstring: (probability, normalised density matrix)},
    gates and noise on Aer, projections between segments in numpy. Every clbit is written
    at most once, so a path is identified by the final clbit string (highest clbit first)."""
    import numpy as np
    from qiskit.circuit import IfElseOp
    from qiskit.quantum_info import DensityMatrix
    from qiskit_aer.library import SetDensityMatrix

    n = qc.num_qubits
    qindex = {q: i for i, q in enumerate(qc.qubits)}
    cindex = {c: i for i, c in enumerate(qc.clbits)}
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    leaves = {}

    def flush(segment, rho):
        if not segment:
            return rho
        seg = QuantumCircuit(n)
        seg.append(SetDensityMatrix(DensityMatrix(rho)), range(n))
        for operation, qubits in segment:
            seg.append(operation, qubits)
        seg.save_density_matrix()
        return np.asarray(sim.run(seg).result().data()["density_matrix"])

    def go(i, rho, weight, cbits, written, segment):
        data = qc.data
        while i < len(data):
            inst = data[i]
            op = inst.operation
            if op.name == "measure":
                rho = flush(segment, rho)
                (q,), (c,) = [qindex[x] for x in inst.qubits], [cindex[x] for x in inst.clbits]
                assert c not in written, "fixture circuits write every clbit once"
                idx = np.arange(2**n)
                for outcome in (0, 1):
                    keep = ((idx >> q) & 1) == outcome
                    branch = np.where(np.outer(keep, keep), rho, 0)
                    p = float(np.real(np.trace(branch)))
                    if p > 1e-14:
                        nxt = list(cbits)
                        nxt[c] = outcome
                        go(i + 1, branch / p, weight * p, nxt, written | {c}, [])
                return
            if isinstance(op, IfElseOp):
                block = op.blocks[0] if _condition_holds(op.condition, cbits, cindex) else (
                    op.blocks[1] if len(op.blocks) > 1 else None)
                if block is not None:
                    mapping = [qindex[x] for x in inst.qubits]
                    for sub in block.data:
                        assert sub.operation.name not in ("measure", "if_else"), "no nested control flow"
                        segment = segment + [(sub.operation, [mapping[block.find_bit(x).index] for x in sub.qubits])]
            else:
                assert op.name != "barrier", "fixture circuits have no barriers"
                segment = segment + [(op, [qindex[x] for x in inst.qubits])]
            i += 1
        rho = flush(segment, rho)
        key = "".join(str(b) for b in reversed(cbits))
        assert key not in leaves, key
        leaves[key] = (weight, rho)

    zero = np.zeros((2**n, 2**n), dtype=complex)
    zero[0, 0] = 1.0
    go(0, zero, 1.0, [0] * qc.num_clbits, frozenset(), [])
    assert abs(sum(w for w, _ in leaves.values()) - 1.0) < 1e-12
    return leaves


def noise_kraus(spec, gate):
    """Kraus operators of the error Aer's model applies after the one-qubit `gate` (None
    without one): the same error entries `rules_noise_model` adds."""
    from qiskit.quantum_info import Kraus

    assert gate.num_qubits == 1, "conditioned gates of the fixtures are one-qubit"
    if "one_qubit" not in spec or gate.name not in ONE_QUBIT_GATES:
        return None
    return list(Kraus(quantum_error(spec["one_qubit"]).to_quantumchannel()).data)


def deferred_twin(qc, spec):
    """The deferred-measurement twin of the dynamic circuit `qc`, to run on Aer's
    density_matrix method without any measurement: `measure q -> c` is a CX from q onto a
    fresh record qubit (after it, the readout confusion of `spec` as a classical flip
    channel on the record), a conditioned gate is the gate on the target when the records
    of the condition read its value (the complement for `else`), and its noise is a Kraus
    instruction {P_other ⊗ I, P_match ⊗ K_i} on (target, records), so it applies only when
    the branch runs. CX and controlled gates are unitary matrices, which the noise model
    does not name; unconditioned gates keep their names. Returns (circuit, records) with
    `records[c]` the record qubit of clbit c's last write."""
    import numpy as np
    from qiskit.circuit import IfElseOp
    from qiskit.circuit.library import CXGate
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Kraus

    n = qc.num_qubits
    measures = sum(1 for inst in qc.data if inst.operation.name == "measure")
    twin = QuantumCircuit(n + measures)
    qindex = {q: i for i, q in enumerate(qc.qubits)}
    cindex = {c: i for i, c in enumerate(qc.clbits)}
    records = {}
    cx = np.asarray(CXGate().to_matrix())
    next_record = n
    for inst in qc.data:
        op = inst.operation
        qubits = [qindex[x] for x in inst.qubits]
        if op.name == "measure":
            rec = next_record
            next_record += 1
            twin.append(UnitaryGate(cx), [qubits[0], rec])
            if "readout" in spec:
                p01, p10 = spec["readout"]
                twin.append(Kraus([np.sqrt(1 - p01) * np.diag([1.0, 0.0]),
                                   np.sqrt(p01) * np.array([[0.0, 0.0], [1.0, 0.0]]),
                                   np.sqrt(1 - p10) * np.diag([0.0, 1.0]),
                                   np.sqrt(p10) * np.array([[0.0, 1.0], [0.0, 0.0]])]), [rec])
            records[cindex[inst.clbits[0]]] = rec
        elif isinstance(op, IfElseOp):
            target, value = op.condition
            bits = list(target) if hasattr(target, "__len__") else [target]
            controls = [records[cindex[b]] for b in bits]
            match = np.zeros(2 ** len(controls))
            match[int(value)] = 1.0  # `True` would index as a mask; bit i of the value is bit i of the register
            for block, matching in zip(op.blocks, (True, False)):
                projector = np.diag(match if matching else 1.0 - match)
                other = np.eye(len(match)) - projector
                mapping = [qindex[x] for x in inst.qubits]
                for sub in block.data:
                    assert sub.operation.name not in ("measure", "if_else"), "no nested control flow"
                    (t,) = [mapping[block.find_bit(x).index] for x in sub.qubits]
                    qargs = [t] + controls
                    gate = np.asarray(sub.operation.to_matrix())
                    twin.append(UnitaryGate(np.kron(projector, gate) + np.kron(other, np.eye(2))), qargs)
                    ks = noise_kraus(spec, sub.operation)
                    if ks is not None:
                        twin.append(Kraus([np.kron(projector, k) for k in ks] + [np.kron(other, np.eye(2))]), qargs)
        else:
            assert op.name != "barrier", "fixture circuits have no barriers"
            twin.append(op, qubits)
    return twin, records


def twin_reference(qc, spec, nm):
    """Exact reference from the twin on Aer's density_matrix method: the probability of
    each final clbit string (the diagonal over the records of the last writes) and the
    outcome-averaged state of the system qubits (the records traced out)."""
    import numpy as np
    from qiskit.quantum_info import DensityMatrix, partial_trace

    twin, records = deferred_twin(qc, spec if spec is not None else {})
    n, total = qc.num_qubits, twin.num_qubits
    twin.save_density_matrix()
    rho = np.asarray(AerSimulator(method="density_matrix", noise_model=nm).run(twin).result().data()["density_matrix"])
    system = partial_trace(DensityMatrix(rho), list(range(n, total))).data
    probabilities = {}
    for i, p in enumerate(np.real(np.diag(rho))):
        bits = [(i >> records[c]) & 1 if c in records else 0 for c in range(qc.num_clbits)]
        key = "".join(str(b) for b in reversed(bits))
        probabilities[key] = probabilities.get(key, 0.0) + float(p)
    probabilities = {k: p for k, p in probabilities.items() if p > 1e-15}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-12
    return probabilities, system


def check_against_aer(name, qc, nm, probabilities, average, leaves):
    """The twin's reference against Aer's own run of the dynamic circuit: sampled path
    frequencies (5σ) and the mean of the per-shot states (0.02, 5σ of an element's mean).
    With `leaves` (no readout error, so a path fixes the state): the tree's states against
    the per-shot states and Aer's `conditional=True` saves (1e-10), and the tree's average
    against the twin's (1e-10)."""
    import numpy as np

    run = qc.copy()
    run.save_density_matrix(pershot=True, label="shots")
    run.save_density_matrix(conditional=True, label="cond")
    run.save_probabilities_dict(conditional=True, label="cond_probabilities")
    result = AerSimulator(method="density_matrix", noise_model=nm).run(
        run, shots=M11_SHOTS, seed_simulator=11, memory=True).result()
    data = result.data()
    memory = [m.replace(" ", "") for m in result.get_memory()]
    seen = {}
    for bits in memory:
        seen[bits] = seen.get(bits, 0) + 1
    for bits in set(seen) | set(probabilities):
        p = probabilities.get(bits, 0.0)
        sigma = math.sqrt(max(p * (1 - p), 1e-12) / M11_SHOTS)
        assert abs(seen.get(bits, 0) / M11_SHOTS - p) <= 5 * sigma + 1e-9, f"{name}: {bits} Aer {seen.get(bits, 0) / M11_SHOTS} vs twin {p}"
    mean = np.mean([np.asarray(r) for r in data["shots"]], axis=0)
    assert float(np.max(np.abs(mean - average))) < 0.02, f"{name}: mean of Aer's shot states differs from the twin"
    if leaves is None:
        return
    assert set(leaves) == set(probabilities), name
    for bits, (p, rho) in leaves.items():
        assert abs(p - probabilities[bits]) < 1e-12, f"{name}: {bits} tree {p} vs twin {probabilities[bits]}"
    tree_average = sum(w * rho for w, rho in leaves.values())
    assert float(np.max(np.abs(tree_average - average))) < 1e-10, f"{name}: tree and twin averages differ"
    for bits, rho in zip(memory, data["shots"]):
        diff = float(np.max(np.abs(np.asarray(rho) - leaves[bits][1])))
        assert diff < 1e-10, f"{name}: path {bits} differs from Aer's shot state by {diff}"
    width = qc.num_clbits
    for key, rho in data["cond"].items():
        bits = format(int(key, 16), f"0{width}b")
        diff = float(np.max(np.abs(np.asarray(rho) - leaves[bits][1])))
        assert diff < 1e-10, f"{name}: conditional state {bits} differs by {diff}"
        diag = np.real(np.diag(leaves[bits][1]))
        for index, p in data["cond_probabilities"][key].items():
            assert abs(p - diag[index]) < 1e-10, f"{name}: conditional probabilities {bits}"


def readout_condition_probe():
    """Aer's conditions read the recorded (misread) bit, not the true outcome: qubit 0 is
    read wrongly with certainty, qubit 1 is read correctly and flipped when clbit 0 is 1."""
    from qiskit_aer.noise import NoiseModel, ReadoutError

    rows = []
    for true_bit in (0, 1):
        qc = QuantumCircuit(2, 2)
        if true_bit:
            qc.x(0)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)
        qc.measure(1, 1)
        nm = NoiseModel()
        nm.add_readout_error(ReadoutError([[0.0, 1.0], [1.0, 0.0]]), [0])
        counts = AerSimulator(method="density_matrix", noise_model=nm).run(
            qc, shots=256, seed_simulator=3).result().get_counts()
        misread = 1 - true_bit
        expected = f"{misread}{misread}"  # clbit 1 = clbit 0 only if the condition read the misread bit
        assert counts == {expected: 256}, counts
        rows.append({"true_outcome": true_bit, "recorded": misread, "counts": counts,
                     "condition_read": "recorded"})
    return {"name": "condition_reads_the_misread_bit", "rows": rows}


def write_m11():
    import numpy as np
    from qiskit.quantum_info import Pauli

    def pairs(rho):
        return [[float(z.real), float(z.imag)] for z in np.asarray(rho).reshape(-1)]

    rng = np.random.default_rng(11)
    cases = []
    for name, qc, spec in m11_cases():
        tqc = to_qcore_basis(qc)
        nm = rules_noise_model(spec) if spec is not None else None
        probabilities, average = twin_reference(tqc, spec, nm)
        # With a readout error a path no longer fixes the state, so no per-path states.
        leaves = None if spec is not None and "readout" in spec else outcome_tree(tqc, nm)
        check_against_aer(name, tqc, nm, probabilities, average, leaves)
        n = tqc.num_qubits
        expectations = [{"label": label, "value": float(np.real(np.trace(average @ Pauli(label).to_matrix())))}
                        for label in density_matrix_labels(n, rng)]
        case = {"name": name, "num_qubits": n, "num_clbits": tqc.num_clbits,
                "qasm": qasm3.dumps(tqc), "noise": spec,
                "probabilities": probabilities, "density_matrix": pairs(average)}
        if leaves is not None:
            case["branches"] = [{"clbits": bits, "probability": float(w), "density_matrix": pairs(rho)}
                                for bits, (w, rho) in sorted(leaves.items())]
        case["expectations"] = expectations
        cases.append(case)
    probe = readout_condition_probe()
    generator = dict(GENERATOR, method="deferred-measurement twin on AerSimulator(method='density_matrix') "
                                       "(CX onto a record qubit per measure, readout confusion as a flip "
                                       "channel on the record, conditioned gates as controlled unitaries "
                                       "with their noise as Kraus on target + records): probabilities of "
                                       "the final clbit string (highest clbit first) and density_matrix, "
                                       "the outcome-averaged state of the circuit's qubits, row-major as "
                                       "[re, im] pairs; branches (cases without readout error) hold each "
                                       "path's normalised state from gate segments run on Aer with "
                                       "projections between them; expectations Tr(rho P) of the averaged "
                                       f"state; every case checked against Aer's run of the dynamic "
                                       f"circuit ({M11_SHOTS} shots: counts 5σ, mean shot state 0.02; "
                                       "per path, per-shot and conditional=True states 1e-10)")
    OUT_M11.write_text(json.dumps({"generator": generator, "cases": cases, "aer_probes": [probe]},
                                  indent=1) + "\n")
    print(f"wrote {len(cases)} feed-forward cases to {OUT_M11}")


# ---------------------------------------------------------------- M12: classical control flow

M12_SHOTS = 20_000
# A path whose absolute probability falls to this or below is dropped (design #163, D5,
# NEGLIGIBLE_PATH); the dropped total is recorded per case and must stay below 1e-12.
M12_NEGLIGIBLE_PATH = 1e-15


def _rus_attempt(qc):
    """One attempt on the ancilla q1 (reset first): a phase kicked onto it from q0, then
    measured into c[0]; 1 is a failure, with probability sin²(1.1) times q0's |1⟩ weight."""
    qc.reset(1)
    qc.h(1)
    qc.cp(2.2, 1, 0)
    qc.h(1)
    qc.measure(1, 0)


def _rus_undo(qc):
    """After a failure q0 is |1⟩ up to phase; rotate it back into a superposition, so
    every retry fails again with probability sin²(1.1)·cos²(0.8) ≈ 0.38."""
    qc.rz(-0.45, 0)
    qc.ry(1.6, 0)


def rus_while():
    """Repeat-until-success as a `while`: attempt, then undo and retry while c[0] is 1;
    on success a final rotation."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c)
    qc.ry(1.1, 0)
    _rus_attempt(qc)
    with qc.while_loop((c[0], 1)):
        _rus_undo(qc)
        _rus_attempt(qc)
    qc.ry(0.3, 0)
    qc.s(0)
    return qc


def rus_for_break():
    """At most four attempts as a `for` over range(4) that leaves with `break` on success;
    a failure is undone before the next attempt."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c)
    qc.ry(1.1, 0)
    with qc.for_loop(range(4)):
        _rus_attempt(qc)
        with qc.if_test((c[0], 0)):
            qc.break_loop()
        _rus_undo(qc)
    return qc


def _encode(qc):
    qc.ry(0.8, 0)
    qc.rz(0.5, 0)
    qc.cx(0, 1)
    qc.cx(0, 2)


def _syndrome(qc, syn):
    qc.reset(3)
    qc.reset(4)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(1, 4)
    qc.cx(2, 4)
    qc.measure(3, syn[0])
    qc.measure(4, syn[1])


def syndrome_rounds_for():
    """Three rounds as a `for` over range(3): a partial flip on q1, the syndrome of (q0,q1)
    and (q1,q2) into a 2-bit register, correction on register values."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    _encode(qc)
    with qc.for_loop(range(3)):
        qc.rx(0.5, 1)
        _syndrome(qc, syn)
        with qc.if_test((syn, 1)):
            qc.x(0)
        with qc.if_test((syn, 3)):
            qc.x(1)
        with qc.if_test((syn, 2)):
            qc.x(2)
    return qc


def syndrome_rounds_continue():
    """Three rounds as a `for`: a partial flip on q2 each round, the syndrome, and a zero
    syndrome `continue`s past the rest of the round: the correction and an unconditional
    rx on q0 that only rounds with a nonzero syndrome apply (so a `continue` that does
    nothing changes the counts)."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    _encode(qc)
    with qc.for_loop(range(3)):
        qc.rx(0.6, 2)
        _syndrome(qc, syn)
        with qc.if_test((syn, 0)):
            qc.continue_loop()
        with qc.if_test((syn, 2)):
            qc.x(2)
        with qc.if_test((syn, 1)):
            qc.x(0)
        qc.rx(0.4, 0)
    return qc


def switch_decoder():
    """The bit-flip code of M11 with a partial flip on q1, decoded by a `switch` on the
    syndrome register: 1 → X q0, 3 → X q1, 2 → X q2, default empty."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit import CASE_DEFAULT

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    _encode(qc)
    qc.rx(1.2, 1)
    _syndrome(qc, syn)
    with qc.switch(syn) as case:
        with case(1):
            qc.x(0)
        with case(3):
            qc.x(1)
        with case(2):
            qc.x(2)
        with case(CASE_DEFAULT):
            pass
    return qc


M12_NOISE_RUS = M11_NOISE_RUS
M12_NOISE_CODE = M11_NOISE_CODE


def m12_cases():
    """(name, circuit, noise spec or None); built on demand, as m11_cases."""
    return [
        ("rus_while", rus_while(), None),
        ("rus_while_damping_pauli", rus_while(), M12_NOISE_RUS),
        ("rus_for_break", rus_for_break(), None),
        ("rus_for_break_damping_pauli", rus_for_break(), M12_NOISE_RUS),
        ("syndrome_rounds_for", syndrome_rounds_for(), None),
        ("syndrome_rounds_for_depolarizing", syndrome_rounds_for(), M12_NOISE_CODE),
        ("syndrome_rounds_continue", syndrome_rounds_continue(), None),
        ("syndrome_rounds_continue_depolarizing", syndrome_rounds_continue(), M12_NOISE_CODE),
        ("switch_decoder", switch_decoder(), None),
        ("switch_decoder_depolarizing", switch_decoder(), M12_NOISE_CODE),
        ("switch_decoder_readout_depolarizing", switch_decoder(), dict(M12_NOISE_CODE, readout=[0.08, 0.12])),
    ]


def _resolve_condition(condition, block, cmap):
    """`condition` (on `block`'s bits) as (global clbits, value), bit i of value = clbits[i]."""
    target, value = condition
    bits = list(target) if hasattr(target, "__len__") else [target]
    return [cmap[block.find_bit(b).index] for b in bits], int(value)


def _register_value(clbits, cbits):
    return sum(cbits[c] << k for k, c in enumerate(clbits))


def _expr_mask(width):
    return (1 << width) - 1


def evaluate_expr(e, block, cmap, cbits, slots):
    """The value of a Qiskit `expr` tree as an int (a Bool is 0 or 1), by the rules of
    docs/classical-variables.md D2, written independently of Q-Core's evaluator: Uint
    Add, Sub, Mul and Shl wrap modulo 2^n, Shr is logical (a shift by n or more gives 0),
    Div rounds toward zero, comparisons are unsigned, BitNot flips the n bits, a cast to
    a narrower Uint keeps the low bits, Uint -> Bool is non-zero. `block` and `cmap` map
    the clbits of the block holding the instruction to the circuit's; `slots` maps each
    declared variable to its place in `cbits` after the circuit's clbits.

    M21 (docs/classical-extensions.md D2) adds Float values as Python floats (IEEE
    binary64, one rounding per operator; a division by zero gives ±inf or NaN), NEGATE,
    the casts to and from Float (Float -> Uint truncates toward zero and must fit, NaN
    included; Float -> Bool is x != 0.0) and Index (bit k of a Uint, bit 0 the least
    significant, k below the width)."""
    from qiskit.circuit import Clbit, ClassicalRegister
    from qiskit.circuit.classical import expr, types

    def go(node):
        if isinstance(node, expr.Value):
            if isinstance(node.type, types.Float):
                return float(node.value)
            return int(node.value)
        if isinstance(node, expr.Index):
            target, k = go(node.target), go(node.index)
            assert k < node.target.type.width, f"index {k} out of range"
            return (target >> k) & 1
        if isinstance(node, expr.Var):
            var = node.var
            if isinstance(var, Clbit):
                return cbits[cmap[block.find_bit(var).index]]
            if isinstance(var, ClassicalRegister):
                return _register_value([cmap[block.find_bit(b).index] for b in var], cbits)
            return cbits[slots[var]]
        if isinstance(node, expr.Cast):
            v = go(node.operand)
            if isinstance(node.type, types.Float):
                return float(v)          # int -> float rounds to nearest even
            if isinstance(node.type, types.Bool):
                return int(v != 0)
            if isinstance(node.operand.type, types.Float):
                assert v == v, "cast of NaN to uint"
                t = int(v)               # truncates toward zero
                assert 0 <= t <= _expr_mask(node.type.width), f"cast of {v} out of range"
                return t
            return v & _expr_mask(node.type.width)
        if isinstance(node, expr.Unary):
            v = go(node.operand)
            if node.op == expr.Unary.Op.NEGATE:
                assert isinstance(node.type, types.Float), node.type
                return -v
            if node.op == expr.Unary.Op.LOGIC_NOT:
                return int(v == 0)
            assert node.op == expr.Unary.Op.BIT_NOT, node.op
            if isinstance(node.type, types.Bool):
                return 1 - v
            return ~v & _expr_mask(node.type.width)
        assert isinstance(node, expr.Binary), type(node)
        a, b, op = go(node.left), go(node.right), node.op
        if isinstance(node.left.type, types.Float):
            return _float_binary(op, a, b)
        width = node.type.width if isinstance(node.type, types.Uint) else 1
        if op == expr.Binary.Op.BIT_AND:
            return a & b
        if op == expr.Binary.Op.BIT_OR:
            return a | b
        if op == expr.Binary.Op.BIT_XOR:
            return a ^ b
        if op == expr.Binary.Op.LOGIC_AND:
            return int(a != 0 and b != 0)
        if op == expr.Binary.Op.LOGIC_OR:
            return int(a != 0 or b != 0)
        if op == expr.Binary.Op.EQUAL:
            return int(a == b)
        if op == expr.Binary.Op.NOT_EQUAL:
            return int(a != b)
        if op == expr.Binary.Op.LESS:
            return int(a < b)
        if op == expr.Binary.Op.LESS_EQUAL:
            return int(a <= b)
        if op == expr.Binary.Op.GREATER:
            return int(a > b)
        if op == expr.Binary.Op.GREATER_EQUAL:
            return int(a >= b)
        if op == expr.Binary.Op.ADD:
            return (a + b) & _expr_mask(width)
        if op == expr.Binary.Op.SUB:
            return (a - b) & _expr_mask(width)
        if op == expr.Binary.Op.MUL:
            return (a * b) & _expr_mask(width)
        if op == expr.Binary.Op.DIV:
            assert b != 0, "division by zero"
            return a // b
        if op == expr.Binary.Op.SHIFT_LEFT:
            return 0 if b >= width else (a << b) & _expr_mask(width)
        assert op == expr.Binary.Op.SHIFT_RIGHT, op
        return 0 if b >= width else a >> b

    return go(e)


def _float_binary(op, a, b):
    """A Binary op on two Python floats by IEEE binary64 (docs/classical-extensions.md D2)."""
    from qiskit.circuit.classical import expr

    if op == expr.Binary.Op.ADD:
        return a + b
    if op == expr.Binary.Op.SUB:
        return a - b
    if op == expr.Binary.Op.MUL:
        return a * b
    if op == expr.Binary.Op.DIV:
        if b == 0.0:             # Python raises; IEEE gives NaN or a signed infinity
            if a == 0.0 or a != a:
                return math.nan
            return math.copysign(math.inf, a) * math.copysign(1.0, b)
        return a / b
    comparisons = {
        expr.Binary.Op.EQUAL: lambda: a == b, expr.Binary.Op.NOT_EQUAL: lambda: a != b,
        expr.Binary.Op.LESS: lambda: a < b, expr.Binary.Op.LESS_EQUAL: lambda: a <= b,
        expr.Binary.Op.GREATER: lambda: a > b, expr.Binary.Op.GREATER_EQUAL: lambda: a >= b,
    }
    assert op in comparisons, f"{op} on Float"
    return int(comparisons[op]())


def _condition_value(condition, block, cmap, cbits, slots):
    """Whether an `if` / `while` condition holds: a legacy (clbit or register, value)
    tuple or an `expr` tree."""
    if isinstance(condition, tuple):
        clbits, value = _resolve_condition(condition, block, cmap)
        return _register_value(clbits, cbits) == value
    return evaluate_expr(condition, block, cmap, cbits, slots) != 0


def _switch_value(target, block, cmap, cbits, slots):
    from qiskit.circuit.classical import expr

    if isinstance(target, expr.Expr):
        return evaluate_expr(target, block, cmap, cbits, slots)
    bits = list(target) if hasattr(target, "__len__") else [target]
    return _register_value([cmap[block.find_bit(b).index] for b in bits], cbits)


def control_flow_tree(qc, spec, nm):
    """The exact output of the dynamic circuit `qc` by its outcome tree: gate segments
    (resets included, exact channels on Aer's density matrix) run on Aer's density_matrix
    method from set_density_matrix, each measurement split into its outcomes and, with a
    readout error in `spec`, each outcome into its recorded values; conditions, `while`
    checks and `switch` values read the recorded register. `if_else`, `while_loop`,
    `for_loop`, `switch_case`, `break_loop` and `continue_loop` are followed per path.

    Returns (finals, dropped, paths): finals maps each final clbit string (highest clbit
    first) to [probability, Σ p ρ, the first path's ρ, whether every path to it left the
    same ρ]; dropped is the total probability of paths dropped at M12_NEGLIGIBLE_PATH."""
    import numpy as np
    from qiskit.circuit import (CASE_DEFAULT, BreakLoopOp, Clbit, ClassicalRegister,
                                ContinueLoopOp, ForLoopOp, IfElseOp, Store, SwitchCaseOp,
                                WhileLoopOp)
    from qiskit.circuit.classical import expr, types
    from qiskit.quantum_info import DensityMatrix
    from qiskit_aer.library import SetDensityMatrix

    n = qc.num_qubits
    num_clbits = qc.num_clbits
    # Declared variables live after the clbits in the classical state.
    slots = {v.var: num_clbits + k for k, v in enumerate(qc.iter_declared_vars())}
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    confusion = None
    if spec is not None and "readout" in spec:
        p01, p10 = spec["readout"]
        confusion = [[1 - p01, p01], [p10, 1 - p10]]  # [true][recorded]
    finals = {}
    dropped = 0.0
    paths = 0

    def flush(segment, rho):
        if not segment:
            return rho
        seg = QuantumCircuit(n)
        seg.append(SetDensityMatrix(DensityMatrix(rho)), range(n))
        for operation, qubits in segment:
            seg.append(operation, qubits)
        seg.save_density_matrix()
        return np.asarray(sim.run(seg).result().data()["density_matrix"])

    # A frame: (block, qubit map, clbit map, next index, kind, loop data), kind one of
    # "body", "for" (loop data: iterations left after this one), "forv" (a `for` whose
    # body uses its loop parameter; loop data: (range values, position, unbound body,
    # parameter), the block being the body bound to values[position]) or "while" (loop
    # data: the resolved condition). Frames are tuples so paths share them safely.
    def child_maps(frame, inst):
        block, qmap, cmap = frame[0], frame[1], frame[2]
        return ([qmap[block.find_bit(x).index] for x in inst.qubits],
                [cmap[block.find_bit(x).index] for x in inst.clbits])

    def unwind_to_loop(frames):
        while frames[-1][4] not in ("for", "forv", "while"):
            frames = frames[:-1]
        return frames

    def walk(frames, rho, weight, cbits, segment):
        nonlocal dropped, paths
        while True:
            block, qmap, cmap, index, kind, data = frames[-1]
            if index >= len(block.data):
                if kind == "body" and len(frames) == 1:
                    break
                rest = frames[:-1]
                if kind == "for" and data > 0:
                    frames = rest + ((block, qmap, cmap, 0, "for", data - 1),)
                elif kind == "forv" and data[1] + 1 < len(data[0]):
                    values, position, raw, parameter = data
                    bound = raw.assign_parameters({parameter: values[position + 1]})
                    frames = rest + ((bound, qmap, cmap, 0, "forv", (values, position + 1, raw, parameter)),)
                elif kind == "while" and _condition_value(data[0], data[1], data[2], cbits, slots):
                    frames = rest + ((block, qmap, cmap, 0, "while", data),)
                else:
                    frames = rest
                continue
            inst = block.data[index]
            frames = frames[:-1] + ((block, qmap, cmap, index + 1, kind, data),)
            op = inst.operation
            if op.name == "measure":
                rho = flush(segment, rho)
                segment = []
                (q,), (c,) = child_maps(frames[-1], inst)
                idx = np.arange(2**n)
                for outcome in (0, 1):
                    keep = ((idx >> q) & 1) == outcome
                    branch = np.where(np.outer(keep, keep), rho, 0)
                    p = float(np.real(np.trace(branch)))
                    recorded = [(outcome, 1.0)] if confusion is None else [(r, confusion[outcome][r]) for r in (0, 1)]
                    for r, pr in recorded:
                        w = weight * p * pr
                        if w <= M12_NEGLIGIBLE_PATH:
                            dropped += max(w, 0.0)
                            continue
                        nxt = list(cbits)
                        nxt[c] = r
                        walk(frames, branch / p, w, nxt, [])
                return
            if isinstance(op, (IfElseOp, WhileLoopOp, ForLoopOp, SwitchCaseOp)):
                qsub, csub = child_maps(frames[-1], inst)
                if isinstance(op, IfElseOp):
                    holds = _condition_value(op.condition, block, cmap, cbits, slots)
                    body = op.blocks[0] if holds else (op.blocks[1] if len(op.blocks) > 1 else None)
                    if body is not None:
                        frames = frames + ((body, qsub, csub, 0, "body", None),)
                elif isinstance(op, WhileLoopOp):
                    if _condition_value(op.condition, block, cmap, cbits, slots):
                        frames = frames + ((op.blocks[0], qsub, csub, 0, "while", (op.condition, block, cmap)),)
                elif isinstance(op, ForLoopOp):
                    indexset, loop_parameter, body = op.params
                    count = len(indexset)
                    if count > 0 and loop_parameter is None:
                        frames = frames + ((body, qsub, csub, 0, "for", count - 1),)
                    elif count > 0:
                        # M21: the loop parameter takes the range's values (not the
                        # iteration count); the body is bound afresh per iteration.
                        values = tuple(indexset)
                        bound = body.assign_parameters({loop_parameter: values[0]})
                        frames = frames + ((bound, qsub, csub, 0, "forv", (values, 0, body, loop_parameter)),)
                else:
                    value = _switch_value(op.target, block, cmap, cbits, slots)
                    for values, body in op.cases_specifier():
                        if any(v is CASE_DEFAULT or v == value for v in values):
                            frames = frames + ((body, qsub, csub, 0, "body", None),)
                            break
                continue
            if isinstance(op, Store):
                value = evaluate_expr(op.rvalue, block, cmap, cbits, slots)
                cbits = list(cbits)
                target = op.lvalue
                if isinstance(target, expr.Index):
                    # M21: one bit of a register or a uint variable.
                    k = evaluate_expr(target.index, block, cmap, cbits, slots)
                    assert k < target.target.type.width, f"store index {k} out of range"
                    var = target.target.var
                    if isinstance(var, ClassicalRegister):
                        cbits[cmap[block.find_bit(var[k]).index]] = int(value != 0)
                    else:
                        cbits[slots[var]] = cbits[slots[var]] & ~(1 << k) | (int(value != 0) << k)
                    continue
                var = target.var
                if isinstance(var, Clbit):
                    cbits[cmap[block.find_bit(var).index]] = int(value != 0)
                elif isinstance(var, ClassicalRegister):
                    for k, b in enumerate(var):
                        cbits[cmap[block.find_bit(b).index]] = (value >> k) & 1
                elif isinstance(target.type, types.Float):
                    cbits[slots[var]] = float(value)
                else:
                    cbits[slots[var]] = int(value != 0) if isinstance(target.type, types.Bool) else value
                continue
            if isinstance(op, BreakLoopOp):
                frames = unwind_to_loop(frames)[:-1]
                continue
            if isinstance(op, ContinueLoopOp):
                frames = unwind_to_loop(frames)
                b, qm, cm, _, k, d = frames[-1]
                frames = frames[:-1] + ((b, qm, cm, len(b.data), k, d),)
                continue
            if op.name == "barrier":
                continue
            qsub, _ = child_maps(frames[-1], inst)
            segment = segment + [(op, qsub)]
        rho = flush(segment, rho)
        paths += 1
        key = "".join(str(b) for b in reversed(cbits[:num_clbits]))
        entry = finals.get(key)
        if entry is None:
            finals[key] = [weight, weight * rho, rho, True]
        else:
            entry[0] += weight
            entry[1] = entry[1] + weight * rho
            entry[3] = entry[3] and float(np.max(np.abs(rho - entry[2]))) < 1e-12

    zero = np.zeros((2**n, 2**n), dtype=complex)
    zero[0, 0] = 1.0
    top = ((qc, list(range(n)), list(range(qc.num_clbits)), 0, "body", None),)
    walk(top, zero, 1.0, [0] * (num_clbits + len(slots)), [])
    assert dropped < 1e-12, f"dropped probability {dropped}"
    assert abs(sum(e[0] for e in finals.values()) + dropped - 1.0) < 1e-12
    return finals, dropped, paths


def check_control_flow_against_aer(name, qc, nm, finals):
    """The tree against Aer's own run of the dynamic circuit: sampled final-register
    frequencies (5σ), the mean of the per-shot states (0.02), and, for each final register
    that every path leaves in one state, the per-shot and conditional=True states (1e-10)."""
    import numpy as np

    run = qc.copy()
    run.save_density_matrix(pershot=True, label="shots")
    run.save_density_matrix(conditional=True, label="cond")
    result = AerSimulator(method="density_matrix", noise_model=nm).run(
        run, shots=M12_SHOTS, seed_simulator=12, memory=True).result()
    data = result.data()
    memory = [m.replace(" ", "") for m in result.get_memory()]
    seen = {}
    for bits in memory:
        seen[bits] = seen.get(bits, 0) + 1
    probabilities = {k: e[0] for k, e in finals.items()}
    for bits in set(seen) | set(probabilities):
        p = probabilities.get(bits, 0.0)
        sigma = math.sqrt(max(p * (1 - p), 1e-12) / M12_SHOTS)
        assert abs(seen.get(bits, 0) / M12_SHOTS - p) <= 5 * sigma + 1e-9, \
            f"{name}: {bits} Aer {seen.get(bits, 0) / M12_SHOTS} vs tree {p}"
    average = sum(e[1] for e in finals.values())
    mean = np.mean([np.asarray(r) for r in data["shots"]], axis=0)
    assert float(np.max(np.abs(mean - average))) < 0.02, f"{name}: mean of Aer's shot states differs from the tree"
    fixed = 0
    for bits, rho in zip(memory, data["shots"]):
        entry = finals[bits]
        if entry[3]:
            fixed += 1
            diff = float(np.max(np.abs(np.asarray(rho) - entry[2])))
            assert diff < 1e-10, f"{name}: path to {bits} differs from Aer's shot state by {diff}"
    width = qc.num_clbits
    for key, rho in data["cond"].items():
        entry = finals[format(int(key, 16), f"0{width}b")]
        if entry[3]:
            diff = float(np.max(np.abs(np.asarray(rho) - entry[2])))
            assert diff < 1e-10, f"{name}: conditional state {key} differs by {diff}"
    return fixed


def _assert_in_basis(qc):
    """Every op of `qc`, inside blocks too, is in Q-Core's basis or a control-flow op."""
    flow = {"measure", "reset", "if_else", "while_loop", "for_loop", "switch_case", "break_loop",
            "continue_loop", "store"}
    for inst in qc.data:
        name = inst.operation.name
        assert name in QCORE_BASIS or name in flow, f"{name} is not in Q-Core's basis"
        for block in getattr(inst.operation, "blocks", ()):
            _assert_in_basis(block)


def write_m12():
    import numpy as np
    from qiskit.quantum_info import Pauli

    def pairs(rho):
        return [[float(z.real), float(z.imag)] for z in np.asarray(rho).reshape(-1)]

    rng = np.random.default_rng(12)
    cases = []
    for name, qc, spec in m12_cases():
        # Built from Q-Core's basis already; `transpile` refuses `break_loop` and
        # `continue_loop` in `basis_gates`, so the circuits are used as built.
        _assert_in_basis(qc)
        tqc = qc
        nm = rules_noise_model(spec) if spec is not None else None
        finals, dropped, paths = control_flow_tree(tqc, spec, nm)
        fixed = check_control_flow_against_aer(name, tqc, nm, finals)
        average = sum(e[1] for e in finals.values())
        n = tqc.num_qubits
        expectations = [{"label": label, "value": float(np.real(np.trace(average @ Pauli(label).to_matrix())))}
                        for label in density_matrix_labels(n, rng)]
        cases.append({
            "name": name, "num_qubits": n, "num_clbits": tqc.num_clbits,
            "qasm": qasm3.dumps(tqc), "noise": spec,
            "probabilities": {k: float(e[0]) for k, e in sorted(finals.items())},
            "dropped": float(dropped), "paths": paths,
            "density_matrix": pairs(average), "expectations": expectations,
        })
        print(f"  {name}: {paths} paths, dropped {dropped:.2e}, {fixed} shot states checked to 1e-10")
    generator = dict(GENERATOR, method="outcome tree: gate segments (resets included) run on "
                                       "AerSimulator(method='density_matrix') from set_density_matrix, "
                                       "each measurement split into its outcomes and, with a readout "
                                       "error, its recorded values; if_else, while_loop, for_loop, "
                                       "switch_case, break_loop and continue_loop followed per path on the "
                                       "recorded register; paths at absolute probability <= "
                                       f"{M12_NEGLIGIBLE_PATH} dropped, their total in 'dropped'. "
                                       "probabilities of the final clbit string (highest clbit first); "
                                       "density_matrix, the outcome-averaged state, row-major as [re, im] "
                                       "pairs; expectations Tr(rho P) of it; every case checked against "
                                       f"Aer's run of the dynamic circuit ({M12_SHOTS} shots: counts 5σ, "
                                       "mean shot state 0.02; per-shot and conditional=True states 1e-10 "
                                       "for final registers that fix the state)")
    OUT_M12.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} control-flow cases to {OUT_M12}")


# ---------------------------------------------------------------- M15: classical variables and expressions
# Design #207, docs/classical-variables.md. Aer 0.17.2 runs conditions built from clbits and
# registers (comparisons, bit and logical operators) but not arithmetic, shifts or standalone
# variables, so the cases split in two: `aer` cases are also run on Aer itself (counts, mean
# shot state, per-shot states); the others are checked against closed forms, against M12's
# register-based twins, or against hand-computed constants.


def expr_conditions_bits():
    """Conditions built from clbits and a register: logical and bit operators, comparisons,
    and a `while` on an expression that measures again until the register leaves 7."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    q, c, out = QuantumRegister(4, "q"), ClassicalRegister(3, "c"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, c, out)
    qc.ry(0.9, 0)
    qc.ry(1.7, 1)
    qc.ry(2.4, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    with qc.if_test(expr.logic_and(c[0], expr.logic_not(c[1]))):
        qc.ry(0.5, 3)
    with qc.if_test(expr.equal(expr.bit_xor(c, 5), 2)):
        qc.rx(1.1, 3)
    with qc.if_test(expr.greater_equal(c, 4)):
        qc.rz(0.7, 3)
        qc.h(3)
    with qc.if_test(expr.logic_or(expr.not_equal(expr.bit_and(c, 3), 0), expr.less(c, 2))):
        qc.ry(0.3, 3)
    with qc.while_loop(expr.equal(c, 7)):
        qc.reset(2)
        qc.ry(1.0, 2)
        qc.measure(2, c[2])
    with qc.if_test(expr.equal(expr.bit_or(c, 4), 7)):
        qc.rx(0.4, 3)
    qc.measure(3, out[0])
    return qc


def store_register_expressions():
    """Top-level stores into registers and a clbit, from literals and from expressions, read
    back by conditions. (Aer 0.17.2 applies a `store` inside an `if` block whatever the
    condition, so no store sits in a block here.)"""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    q = QuantumRegister(3, "q")
    c, d, out = ClassicalRegister(2, "c"), ClassicalRegister(2, "d"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, c, d, out)
    qc.ry(1.1, 0)
    qc.ry(0.7, 1)
    qc.measure([0, 1], [0, 1])
    qc.store(d, expr.bit_xor(c, 3))
    qc.store(c[1], expr.logic_and(c[0], c[1]))
    with qc.if_test(expr.equal(d, 3)):
        qc.ry(0.9, 2)
    with qc.if_test(expr.logic_and(c[0], expr.logic_not(c[1]))):
        qc.rx(1.3, 2)
    qc.store(d, expr.lift(2, types.Uint(2)))
    with qc.if_test(expr.logic_and(expr.equal(d, 2), c[0])):
        qc.rz(0.8, 2)
        qc.h(2)
    qc.measure(2, out[0])
    return qc


M15_PARITY_ANGLES = [0.9, 1.7, 2.4]


def running_parity():
    """A bool variable holds the running parity of three measured bits; q3 turns when it is 1."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    q, c, out = QuantumRegister(4, "q"), ClassicalRegister(3, "c"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, c, out)
    parity = qc.add_var("parity", expr.lift(False))
    for i, angle in enumerate(M15_PARITY_ANGLES):
        qc.ry(angle, i)
        qc.measure(i, c[i])
        qc.store(parity, expr.bit_xor(parity, c[i]))
    with qc.if_test(parity):
        qc.ry(1.2, 3)
    qc.measure(3, out[0])
    return qc


M15_ATTEMPT_ANGLE = 1.3


def counter_while():
    """At most three attempts as a `while` on a counter and the last outcome: measure a
    fresh qubit, count the attempt, stop on a 1; giving up (counter 3) turns q1."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    n = qc.add_var("n", expr.lift(0, types.Uint(3)))
    with qc.while_loop(expr.logic_and(expr.less(n, 3), expr.logic_not(c[0]))):
        qc.reset(0)
        qc.ry(M15_ATTEMPT_ANGLE, 0)
        qc.measure(0, c[0])
        qc.store(n, expr.add(n, 1))
    with qc.if_test(expr.equal(n, 3)):
        qc.rx(0.8, 1)
    qc.measure(1, c[1])
    return qc


def stored_decoder():
    """M12's switch decoder with the syndrome kept in a 2-bit variable that the `switch` reads."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit import CASE_DEFAULT
    from qiskit.circuit.classical import expr, types

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    d = qc.add_var("d", expr.lift(0, types.Uint(2)))
    _encode(qc)
    qc.rx(1.2, 1)
    _syndrome(qc, syn)
    qc.store(d, syn)
    with qc.switch(d) as case:
        with case(1):
            qc.x(0)
        with case(3):
            qc.x(1)
        with case(2):
            qc.x(2)
        with case(CASE_DEFAULT):
            pass
    return qc


def counted_syndrome_rounds():
    """M12's three syndrome rounds as a `while` on a round counter, the syndrome kept in a
    variable that the corrections test."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    rounds = qc.add_var("rounds", expr.lift(0, types.Uint(2)))
    d = qc.add_var("d", expr.lift(0, types.Uint(2)))
    _encode(qc)
    with qc.while_loop(expr.less(rounds, 3)):
        qc.rx(0.5, 1)
        _syndrome(qc, syn)
        qc.store(d, syn)
        with qc.if_test(expr.equal(d, 1)):
            qc.x(0)
        with qc.if_test(expr.equal(d, 3)):
            qc.x(1)
        with qc.if_test(expr.equal(d, 2)):
            qc.x(2)
        qc.store(rounds, expr.add(rounds, 1))
    return qc


def _arith_checks(qc):
    """(label, condition) pairs for `arith_semantics`; every condition is true by the
    hand-computed constant written in it, so the final register is all ones."""
    from qiskit.circuit.classical import expr, types

    u4, u8 = types.Uint(4), types.Uint(8)
    a4 = qc.add_var("a4", expr.lift(15, u4))
    b4 = qc.add_var("b4", expr.lift(1, u4))
    c4 = qc.add_var("c4", expr.lift(9, u4))
    s8 = qc.add_var("s8", expr.lift(200, u8))
    flag = qc.add_var("flag", expr.lift(True))
    return [
        ("add wraps: 15 + 3 = 2", expr.equal(expr.add(a4, 3), 2)),
        ("sub wraps: 1 - 3 = 14", expr.equal(expr.sub(b4, 3), 14)),
        ("mul wraps: 9 * 3 = 11", expr.equal(expr.mul(c4, 3), 11)),
        ("shl drops high bits: 9 << 1 = 2", expr.equal(expr.shift_left(c4, 1), 2)),
        ("shr is logical: 9 >> 1 = 4", expr.equal(expr.shift_right(c4, 1), 4)),
        ("shl by the width is 0", expr.equal(expr.shift_left(c4, 5), 0)),
        ("shr by the width is 0", expr.equal(expr.shift_right(c4, 4), 0)),
        ("div rounds down: 9 / 2 = 4", expr.equal(expr.div(c4, 2), 4)),
        ("div: 15 / 4 = 3", expr.equal(expr.div(a4, 4), 3)),
        ("bit_not masks: ~9 = 6", expr.equal(expr.bit_not(c4), 6)),
        ("bit_xor: 15 ^ 9 = 6", expr.equal(expr.bit_xor(a4, c4), 6)),
        ("bit_and: 15 & 9 = 9", expr.equal(expr.bit_and(a4, c4), 9)),
        ("bit_or: 1 | 6 = 7", expr.equal(expr.bit_or(b4, 6), 7)),
        ("narrowing cast keeps the low bits: 200 -> 8", expr.equal(expr.cast(s8, u4), 8)),
        ("cast to bool: 9 is true", expr.cast(c4, types.Bool())),
        ("mixed widths add without wrap: 15 + 200 = 215", expr.equal(expr.add(a4, s8), 215)),
        ("wide add wraps at 8 bits: 200 + 100 = 44", expr.equal(expr.add(s8, 100), 44)),
        ("mixed widths compare unsigned: 9 < 200", expr.less(c4, s8)),
        ("not greater: !(9 > 200)", expr.logic_not(expr.greater(c4, s8))),
        ("logic_and on a cast and a bool", expr.logic_and(expr.cast(a4, types.Bool()), flag)),
        ("logic_or of two false operands is false", expr.logic_not(
            expr.logic_or(expr.logic_not(flag), expr.logic_not(expr.cast(a4, types.Bool()))))),
        ("not_equal", expr.not_equal(a4, c4)),
        ("less_equal on equal values", expr.less_equal(c4, 9)),
        ("greater_equal is false below", expr.logic_not(expr.greater_equal(b4, 2))),
    ], a4


def arith_semantics():
    """Every operator of docs/classical-variables.md D2 on hand-computed values; each check
    turns q0, measures it into its own clbit and resets it. A last `store` wraps a variable."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    scratch = QuantumCircuit()
    names, _ = _arith_checks(scratch)
    q, c = QuantumRegister(1, "q"), ClassicalRegister(len(names) + 1, "c")
    qc = QuantumCircuit(q, c)
    checks, a4 = _arith_checks(qc)
    for k, (_, condition) in enumerate(checks):
        with qc.if_test(condition):
            qc.x(0)
        qc.measure(0, c[k])
        qc.reset(0)
    qc.store(a4, expr.add(a4, 1))
    with qc.if_test(expr.equal(a4, 0)):
        qc.x(0)
    qc.measure(0, c[len(checks)])
    return qc


def m15_cases():
    """(name, circuit, noise spec or None, whether Aer runs the circuit itself)."""
    return [
        ("expr_conditions_bits", expr_conditions_bits(), None, True),
        ("expr_conditions_bits_depolarizing", expr_conditions_bits(), M12_NOISE_CODE, True),
        ("store_register_expressions", store_register_expressions(), None, True),
        ("running_parity", running_parity(), None, False),
        ("running_parity_readout_depolarizing", running_parity(), dict(M12_NOISE_CODE, readout=[0.08, 0.12]), False),
        ("counter_while", counter_while(), None, False),
        ("counter_while_damping_pauli", counter_while(), M12_NOISE_RUS, False),
        ("stored_decoder", stored_decoder(), None, False),
        ("stored_decoder_depolarizing", stored_decoder(), M12_NOISE_CODE, False),
        ("counted_syndrome_rounds", counted_syndrome_rounds(), None, False),
        ("counted_syndrome_rounds_depolarizing", counted_syndrome_rounds(), M12_NOISE_CODE, False),
        ("arith_semantics", arith_semantics(), None, False),
    ]


def _marginal(finals, bits_of_key):
    """Total probability of the final clbit strings for which `bits_of_key(key)` holds."""
    return sum(e[0] for k, e in finals.items() if bits_of_key(k))


def check_m15_closed_forms(name, finals):
    """Closed-form and twin checks for the noiseless variable cases (run before writing)."""
    import numpy as np

    if name == "running_parity":
        odd = (1 - float(np.prod([math.cos(a) for a in M15_PARITY_ANGLES]))) / 2
        # key = out c2 c1 c0 (highest clbit first); the parity of c is the XOR of its bits.
        got = _marginal(finals, lambda k: k[1:].count("1") % 2 == 1)
        assert abs(got - odd) < 1e-12, f"{name}: P(parity 1) {got} vs {odd}"
    elif name == "counter_while":
        s = math.sin(M15_ATTEMPT_ANGLE / 2) ** 2
        got_success = _marginal(finals, lambda k: k[1] == "1")      # c[0]
        assert abs(got_success - (1 - (1 - s) ** 3)) < 1e-12, f"{name}: P(success)"
        got_turn = _marginal(finals, lambda k: k[0] == "1")         # c[1]
        assert abs(got_turn - (1 - s) ** 2 * math.sin(0.4) ** 2) < 1e-12, f"{name}: P(q1 = 1)"
    elif name in ("stored_decoder", "counted_syndrome_rounds"):
        twin = switch_decoder() if name == "stored_decoder" else syndrome_rounds_for()
        twin_finals, _, _ = control_flow_tree(twin, None, None)
        assert set(twin_finals) == set(finals), f"{name}: outcomes differ from M12's twin"
        for key, e in finals.items():
            assert abs(e[0] - twin_finals[key][0]) < 1e-12, f"{name}: {key} differs from M12's twin"
            assert float(np.max(np.abs(e[1] - twin_finals[key][1]))) < 1e-10, f"{name}: state differs"
    elif name == "arith_semantics":
        ones = "1" * len(next(iter(finals)))
        assert set(finals) == {ones} and abs(finals[ones][0] - 1.0) < 1e-12, \
            f"{name}: expected every check true, got {sorted(finals)}"


def write_m15():
    import numpy as np
    from qiskit.quantum_info import Pauli

    def pairs(rho):
        return [[float(z.real), float(z.imag)] for z in np.asarray(rho).reshape(-1)]

    rng = np.random.default_rng(15)
    cases = []
    for name, qc, spec, on_aer in m15_cases():
        _assert_in_basis(qc)
        nm = rules_noise_model(spec) if spec is not None else None
        finals, dropped, paths = control_flow_tree(qc, spec, nm)
        if on_aer:
            fixed = check_control_flow_against_aer(name, qc, nm, finals)
            note = f"Aer run: {fixed} shot states checked to 1e-10"
        else:
            note = "not runnable on Aer"
        if spec is None:
            check_m15_closed_forms(name, finals)
        average = sum(e[1] for e in finals.values())
        n = qc.num_qubits
        expectations = [{"label": label, "value": float(np.real(np.trace(average @ Pauli(label).to_matrix())))}
                        for label in density_matrix_labels(n, rng)]
        cases.append({
            "name": name, "num_qubits": n, "num_clbits": qc.num_clbits,
            "qasm": qasm3.dumps(qc), "noise": spec, "aer": on_aer,
            "probabilities": {k: float(e[0]) for k, e in sorted(finals.items())},
            "dropped": float(dropped), "paths": paths,
            "density_matrix": pairs(average), "expectations": expectations,
        })
        print(f"  {name}: {paths} paths, dropped {dropped:.2e}, {note}")
    generator = dict(GENERATOR, method="outcome tree as M12's: gate segments (resets included) run on "
                                       "AerSimulator(method='density_matrix') from set_density_matrix, "
                                       "each measurement split into its outcomes and, with a readout error, "
                                       "its recorded values; the classical state (clbits and variables) is "
                                       "tracked by an independent Python evaluator of Qiskit's expr trees "
                                       "with the rules of docs/classical-variables.md D2 (Uint Add, Sub, "
                                       "Mul and Shl wrap, Shr logical, Div rounds toward zero, narrowing "
                                       "casts keep the low bits); if_else, while_loop, switch_case and store "
                                       "are followed per path; paths at absolute probability <= "
                                       f"{M12_NEGLIGIBLE_PATH} dropped, their total in 'dropped'. "
                                       "probabilities of the final clbit string (highest clbit first), "
                                       "density_matrix the outcome-averaged state, row-major as [re, im] "
                                       "pairs, expectations Tr(rho P) of it. Cases with 'aer': true are also "
                                       f"run on Aer ({M12_SHOTS} shots: counts 5 sigma, mean shot state "
                                       "0.02, per-shot and conditional=True states 1e-10); the others use "
                                       "variables or arithmetic that Aer 0.17.2 cannot run and are checked "
                                       "against closed forms, M12's register-based twins or hand constants")
    OUT_M15.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} classical-variable cases to {OUT_M15}")


# ---------------------------------------------------------------- M21: float variables, Index and loop angles
# Design #319, docs/classical-extensions.md. Aer 0.17.2 runs loop-parameter angles (cases with
# 'aer': true, also checked against the unrolled circuit) but neither Float variables nor
# Index, so those cases rest on the outcome tree with the evaluator's M21 rules and on
# closed forms, M15's and M12's twins, or hand-computed constants.
#
# Loop parameters are named explicitly: Qiskit names an unnamed one `_loop_i_<k>` from a
# process-wide counter, so its text would depend on what ran before. Every range has a
# positive step: Qiskit 2.6.2 writes the inclusive end of `range(a, b, s)` as `b - 1`
# for any step, which is right for s > 0 but wrong for s < 0 (`range(4, 0, -2)` becomes
# `[4:-2:-1]`, which is 4, 2, 0), so text with a negative step does not mean the circuit.

M21_INPUT_VALUE = 0.37
M21_BREAK_ANGLES = [0.4 + 0.3 * i for i in range(4)]
M21_MEAN_WEIGHTS = [0.5, 0.25, 0.125]


def loop_angles_n2():
    """Loop-parameter angles in `ry` and `cp`, and a second loop with a step of 2."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.h(1)
    with qc.for_loop(range(3), Parameter("i")) as i:
        qc.ry(0.1 + 0.3 * i, 0)
        qc.cp(0.2 * i - 0.5, 0, 1)
    with qc.for_loop(range(1, 6, 2), Parameter("j")) as j:
        qc.rz(0.25 * j, 1)
    qc.h(1)
    qc.measure([0, 1], [0, 1])
    return qc


def nested_loop_angles_n2():
    """Two nested loops; one angle uses both loop parameters, `u` takes one per slot."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    with qc.for_loop(range(2), Parameter("i")) as i:
        with qc.for_loop(range(1, 4, 2), Parameter("j")) as j:
            qc.rz(0.5 * i + 0.25 * j - 1, 0)
            qc.u(i, 0.1, j, 0)
            qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def loop_angle_input(bound):
    """A loop angle summed with an `input` parameter (`rx(th + 2*i)`), bound to
    M21_INPUT_VALUE when `bound`."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(1, "q"), ClassicalRegister(1, "c")
    qc = QuantumCircuit(q, c)
    th = Parameter("th")
    qc.h(0)
    with qc.for_loop(range(2), Parameter("i")) as i:
        qc.rx(th + 2 * i, 0)
        qc.rz(0.7 * i, 0)
    qc.measure(0, 0)
    return qc.assign_parameters({th: M21_INPUT_VALUE}) if bound else qc


def loop_angle_break():
    """Up to four attempts with the angle growing by the loop parameter; a 1 breaks out.
    A failure (c[0] still 0) turns q1."""
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    with qc.for_loop(range(4), Parameter("i")) as i:
        qc.reset(0)
        qc.ry(0.4 + 0.3 * i, 0)
        qc.measure(0, c[0])
        with qc.if_test((c[0], 1)):
            qc.break_loop()
    with qc.if_test((c[0], 0)):
        qc.rx(0.8, 1)
    qc.measure(1, c[1])
    return qc


def float_running_mean():
    """A float accumulator of weighted measured bits steers two `if`s, one through `-acc`."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    q, c, out = QuantumRegister(4, "q"), ClassicalRegister(3, "c"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(q, c, out)
    acc = qc.add_var("acc", expr.lift(0.0))
    for i, (angle, w) in enumerate(zip(M15_PARITY_ANGLES, M21_MEAN_WEIGHTS)):
        qc.ry(angle, i)
        qc.measure(i, c[i])
        qc.store(acc, expr.add(acc, expr.mul(expr.cast(c[i], types.Float()), expr.lift(w))))
    neg = qc.add_var("neg", expr.lift(0.0))
    qc.store(neg, expr.negate(acc))
    with qc.if_test(expr.greater(acc, expr.lift(0.3))):
        qc.ry(1.2, 3)
    with qc.if_test(expr.less(neg, expr.lift(-0.6))):
        qc.rx(0.7, 3)
    qc.measure(3, out[0])
    return qc


def float_while():
    """M15's `counter_while` with a float that grows by 2.5 per attempt instead of a counter:
    x < 10.0 allows three attempts and x > 15.0 marks the third, so the twin is exact."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    q, c = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    x = qc.add_var("x", expr.lift(1.0))
    with qc.while_loop(expr.logic_and(expr.less(x, expr.lift(10.0)), expr.logic_not(c[0]))):
        qc.reset(0)
        qc.ry(M15_ATTEMPT_ANGLE, 0)
        qc.measure(0, c[0])
        qc.store(x, expr.mul(x, expr.lift(2.5)))
    with qc.if_test(expr.greater(x, expr.lift(15.0))):
        qc.rx(0.8, 1)
    qc.measure(1, c[1])
    return qc


def _float_checks(qc):
    """(label, condition) pairs for `float_semantics`; each is true by IEEE binary64 and
    docs/classical-extensions.md D2, so the final register is all ones."""
    from qiskit.circuit.classical import expr, types

    f = types.Float()
    x1 = qc.add_var("x1", expr.lift(0.1))
    x2 = qc.add_var("x2", expr.lift(0.2))
    three = qc.add_var("three", expr.lift(3.0))
    zero = qc.add_var("zero", expr.lift(0.0))
    big = qc.add_var("big", expr.lift(1e308))
    nan = qc.add_var("nan", expr.lift(0.0))
    qc.store(nan, expr.div(zero, zero))
    trunc = qc.add_var("trunc", expr.lift(2.9))
    flag = qc.add_var("flag", expr.lift(True))
    u8 = qc.add_var("u8", expr.lift(200, types.Uint(8)))
    inf = float("inf")
    infinity = qc.add_var("infinity", expr.lift(inf))
    return [
        ("0.1 + 0.2 != 0.3", expr.not_equal(expr.add(x1, x2), expr.lift(0.3))),
        ("0.1 + 0.2 == 0.30000000000000004", expr.equal(expr.add(x1, x2), expr.lift(0.30000000000000004))),
        ("(1 / 3) * 3 == 1", expr.equal(expr.mul(expr.div(expr.lift(1.0), three), three), expr.lift(1.0))),
        ("0.2 - 0.1 == 0.1", expr.equal(expr.sub(x2, x1), x1)),
        ("negate: -0.1 < 0", expr.less(expr.negate(x1), zero)),
        ("-0.0 == 0.0", expr.equal(expr.negate(zero), zero)),
        ("1 / 0 is +inf", expr.greater(expr.div(expr.lift(1.0), zero), big)),
        ("-1 / 0 is -inf", expr.less(expr.div(expr.lift(-1.0), zero), expr.negate(big))),
        ("1 / -0.0 is -inf", expr.less(expr.div(expr.lift(1.0), expr.negate(zero)), expr.negate(big))),
        ("0 / 0 is NaN: nan != nan", expr.not_equal(nan, nan)),
        ("NaN is not equal to itself", expr.logic_not(expr.equal(nan, nan))),
        ("NaN orders false", expr.logic_not(expr.logic_or(expr.less(nan, big), expr.greater_equal(nan, big)))),
        ("1e308 * 10 overflows to inf", expr.greater(expr.mul(big, expr.lift(10.0)), big)),
        ("a subnormal is above 0", expr.greater(expr.mul(expr.lift(2.5e-300), expr.lift(1e-10)), zero)),
        ("underflow to 0", expr.equal(expr.div(expr.lift(1e-320), expr.lift(1e10)), zero)),
        ("bool(NaN) is true", expr.cast(nan, types.Bool())),
        ("bool(-0.0) is false", expr.logic_not(expr.cast(expr.negate(zero), types.Bool()))),
        ("bool(0.1) is true", expr.cast(x1, types.Bool())),
        ("uint[4](2.9) == 2", expr.equal(expr.cast(trunc, types.Uint(4)), 2)),
        ("uint[4](15.99) == 15", expr.equal(expr.cast(expr.lift(15.99), types.Uint(4)), 15)),
        ("uint[4](-0.5) == 0", expr.equal(expr.cast(expr.lift(-0.5), types.Uint(4)), 0)),
        ("uint[8](float(200)) == 200", expr.equal(expr.cast(expr.cast(u8, f), types.Uint(8)), u8)),
        ("float(2^53 + 1) rounds to 2^53",
         expr.equal(expr.cast(expr.lift(2**53 + 1, types.Uint(54)), f), expr.lift(9007199254740992.0))),
        ("float(true) == 1.0", expr.equal(expr.cast(flag, f), expr.lift(1.0))),
        ("float(uint 200) / 8 == 25", expr.equal(expr.div(expr.cast(u8, f), expr.lift(8.0)), expr.lift(25.0))),
        ("1 / 0 == the literal inf", expr.equal(expr.div(expr.lift(1.0), zero), expr.lift(inf))),
        ("-1 / 0 == the literal -inf", expr.equal(expr.div(expr.lift(-1.0), zero), expr.lift(-inf))),
        ("an inf initial value: 1 / inf == 0", expr.equal(expr.div(expr.lift(1.0), infinity), zero)),
        ("inf + -inf is NaN", expr.not_equal(expr.add(infinity, expr.lift(-inf)), expr.add(infinity, expr.lift(-inf)))),
    ], x1


def float_semantics():
    """Every check of `_float_checks`; each turns q0, measures it into its own clbit and
    resets it. A last `store` negates a variable and reads it back."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    scratch = QuantumCircuit()
    names, _ = _float_checks(scratch)
    q, c = QuantumRegister(1, "q"), ClassicalRegister(len(names) + 1, "c")
    qc = QuantumCircuit(q, c)
    checks, x1 = _float_checks(qc)
    for k, (_, condition) in enumerate(checks):
        with qc.if_test(condition):
            qc.x(0)
        qc.measure(0, c[k])
        qc.reset(0)
    qc.store(x1, expr.negate(x1))
    with qc.if_test(expr.equal(x1, expr.lift(-0.1))):
        qc.x(0)
    qc.measure(0, c[len(checks)])
    return qc


M21_INDEX_ANGLES = [0.9, 1.7, 2.4, 1.1]


def index_reads():
    """`Index` reads of a register and a uint variable with constant and measured indices,
    and `Index` stores into the variable and the register."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr, types

    q, c, k, out = (QuantumRegister(5, "q"), ClassicalRegister(3, "c"), ClassicalRegister(1, "k"),
                    ClassicalRegister(1, "out"))
    qc = QuantumCircuit(q, c, k, out)
    for i, angle in enumerate(M21_INDEX_ANGLES):
        qc.ry(angle, i)
    qc.measure([0, 1, 2], [0, 1, 2])
    qc.measure(3, k[0])
    u = qc.add_var("u", expr.lift(0, types.Uint(3)))
    qc.store(u, c)
    qc.store(expr.index(u, 0), expr.logic_not(expr.index(u, 0)))
    at = expr.add(expr.cast(k, types.Uint(2)), 1)        # 1 or 2
    qc.store(expr.index(u, at), expr.lift(True))
    with qc.if_test(expr.index(c, at)):
        qc.ry(0.9, 4)
    with qc.if_test(expr.index(u, 2)):
        qc.rx(0.6, 4)
    with qc.if_test(expr.equal(u, 7)):
        qc.rz(0.5, 4)
        qc.h(4)
    qc.store(expr.index(c, 0), expr.index(u, 1))
    qc.measure(4, out[0])
    return qc


def index_decoder():
    """M12's switch decoder with each case as an `if` on `Index` reads of the syndrome."""
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    q, syn = QuantumRegister(5, "q"), ClassicalRegister(2, "syn")
    qc = QuantumCircuit(q, syn)
    _encode(qc)
    qc.rx(1.2, 1)
    _syndrome(qc, syn)
    s0, s1 = expr.index(syn, 0), expr.index(syn, 1)
    with qc.if_test(expr.logic_and(s0, expr.logic_not(s1))):
        qc.x(0)
    with qc.if_test(expr.logic_and(s0, s1)):
        qc.x(1)
    with qc.if_test(expr.logic_and(expr.logic_not(s0), s1)):
        qc.x(2)
    return qc


def m21_cases():
    """(name, circuit run, circuit written as QASM, parameter values or None, noise spec or
    None, whether Aer runs the circuit itself)."""
    def same(name, qc, spec, on_aer):
        return (name, qc, qc, None, spec, on_aer)

    return [
        same("loop_angles", loop_angles_n2(), None, True),
        same("loop_angles_depolarizing", loop_angles_n2(), M12_NOISE_CODE, True),
        same("nested_loop_angles", nested_loop_angles_n2(), None, True),
        ("loop_angle_input", loop_angle_input(True), loop_angle_input(False), [M21_INPUT_VALUE], None, True),
        same("loop_angle_break", loop_angle_break(), None, True),
        same("loop_angle_break_damping_pauli", loop_angle_break(), M12_NOISE_RUS, True),
        same("float_running_mean", float_running_mean(), None, False),
        same("float_running_mean_readout_depolarizing", float_running_mean(),
             dict(M12_NOISE_CODE, readout=[0.08, 0.12]), False),
        same("float_while", float_while(), None, False),
        same("float_while_damping_pauli", float_while(), M12_NOISE_RUS, False),
        same("float_semantics", float_semantics(), None, False),
        same("index_reads", index_reads(), None, False),
        same("index_reads_depolarizing", index_reads(), M12_NOISE_CODE, False),
        same("index_decoder", index_decoder(), None, False),
        same("index_decoder_depolarizing", index_decoder(), M12_NOISE_CODE, False),
    ]


def _unrolled(qc):
    """`qc` with every `for_loop` unrolled into bound copies of its body (loops of the
    noiseless loop cases hold gates only), as an independent twin of the tree's binding."""
    from qiskit.circuit import ForLoopOp

    out = qc.copy_empty_like()
    for inst in qc.data:
        op = inst.operation
        if isinstance(op, ForLoopOp):
            indexset, parameter, body = op.params
            for value in indexset:
                bound = _unrolled(body.assign_parameters({parameter: value}) if parameter is not None else body)
                out.compose(bound, qubits=inst.qubits, clbits=inst.clbits, inplace=True)
        else:
            out.append(inst)
    return out


def _ry1(theta):
    import numpy as np
    return np.array([[math.cos(theta / 2), -math.sin(theta / 2)], [math.sin(theta / 2), math.cos(theta / 2)]])


def _rx1(theta):
    import numpy as np
    return np.array([[math.cos(theta / 2), -1j * math.sin(theta / 2)], [-1j * math.sin(theta / 2), math.cos(theta / 2)]])


def check_m21_closed_forms(name, qc, finals):
    """Closed-form, twin and unrolled checks for the noiseless M21 cases."""
    import itertools

    import numpy as np

    if name in ("loop_angles", "nested_loop_angles", "loop_angle_input"):
        twin = _unrolled(qc)
        assert not any(inst.operation.name == "for_loop" for inst in twin.data)
        twin_finals, _, _ = control_flow_tree(twin, None, None)
        assert set(twin_finals) == set(finals), f"{name}: outcomes differ from the unrolled circuit"
        for key, e in finals.items():
            assert abs(e[0] - twin_finals[key][0]) < 1e-12, f"{name}: {key} differs from the unrolled circuit"
            assert float(np.max(np.abs(e[1] - twin_finals[key][1]))) < 1e-12, f"{name}: state differs"
        if name == "loop_angle_input":
            # rx(th)·rz(0)·rx(th + 2)·rz(0.7) on H|0⟩, by hand.
            plus = np.array([1, 1]) / math.sqrt(2)
            rz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])
            psi = rz(0.7) @ _rx1(M21_INPUT_VALUE + 2) @ rz(0.0) @ _rx1(M21_INPUT_VALUE) @ plus
            assert abs(finals.get("1", [0.0])[0] - abs(psi[1]) ** 2) < 1e-12, f"{name}: P(1)"
    elif name == "loop_angle_break":
        fail = float(np.prod([1 - math.sin(a / 2) ** 2 for a in M21_BREAK_ANGLES]))
        assert abs(_marginal(finals, lambda k: k[1] == "1") - (1 - fail)) < 1e-12, f"{name}: P(success)"
        assert abs(_marginal(finals, lambda k: k[0] == "1") - fail * math.sin(0.4) ** 2) < 1e-12, f"{name}: P(q1)"
    elif name == "float_running_mean":
        expected = 0.0
        for bits in itertools.product((0, 1), repeat=3):
            p = float(np.prod([math.sin(a / 2) ** 2 if b else math.cos(a / 2) ** 2
                               for a, b in zip(M15_PARITY_ANGLES, bits)]))
            acc = sum(b * w for b, w in zip(bits, M21_MEAN_WEIGHTS))
            psi = np.array([1.0, 0.0], dtype=complex)
            if acc > 0.3:
                psi = _ry1(1.2) @ psi
            if -acc < -0.6:
                psi = _rx1(0.7) @ psi
            expected += p * abs(psi[1]) ** 2
        assert abs(_marginal(finals, lambda k: k[0] == "1") - expected) < 1e-12, f"{name}: P(out = 1)"
    elif name in ("float_while", "index_decoder"):
        twin = counter_while() if name == "float_while" else switch_decoder()
        twin_finals, _, _ = control_flow_tree(twin, None, None)
        assert set(twin_finals) == set(finals), f"{name}: outcomes differ from its twin"
        for key, e in finals.items():
            assert abs(e[0] - twin_finals[key][0]) < 1e-12, f"{name}: {key} differs from its twin"
            assert float(np.max(np.abs(e[1] - twin_finals[key][1]))) < 1e-10, f"{name}: state differs"
    elif name == "index_reads":
        # By hand: u = c with bit 0 flipped, then bit (k + 1) set; c[0] := u[1] at the end.
        expected = {}
        for bits in itertools.product((0, 1), repeat=4):
            p = float(np.prod([math.sin(a / 2) ** 2 if b else math.cos(a / 2) ** 2
                               for a, b in zip(M21_INDEX_ANGLES, bits)]))
            c = bits[0] | bits[1] << 1 | bits[2] << 2
            k = bits[3]
            u = (c ^ 1) | 1 << (k + 1)
            psi = np.array([1.0, 0.0], dtype=complex)
            if (c >> (k + 1)) & 1:
                psi = _ry1(0.9) @ psi
            if (u >> 2) & 1:
                psi = _rx1(0.6) @ psi
            if u == 7:
                psi = np.array([[1, 1], [1, -1]]) / math.sqrt(2) @ np.diag([np.exp(-0.25j), np.exp(0.25j)]) @ psi
            c_final = (c & ~1) | ((u >> 1) & 1)
            for out in (0, 1):
                key = f"{out}{k}{c_final:03b}"
                expected[key] = expected.get(key, 0.0) + p * abs(psi[out]) ** 2
        expected = {k: v for k, v in expected.items() if v > 1e-15}
        assert set(expected) == set(finals), f"{name}: outcomes {sorted(finals)} vs {sorted(expected)}"
        for key, v in expected.items():
            assert abs(finals[key][0] - v) < 1e-12, f"{name}: {key} {finals[key][0]} vs {v}"
    elif name == "float_semantics":
        ones = "1" * len(next(iter(finals)))
        assert set(finals) == {ones} and abs(finals[ones][0] - 1.0) < 1e-12, \
            f"{name}: expected every check true, got {sorted(finals)}"


def _assert_in_m21_basis(qc):
    """`_assert_in_basis`, plus `u`, which Q-Core's parser lowers (decision 10)."""
    for inst in qc.data:
        name = inst.operation.name
        if name != "u":
            flow = {"measure", "reset", "if_else", "while_loop", "for_loop", "switch_case",
                    "break_loop", "continue_loop", "store"}
            assert name in QCORE_BASIS or name in flow, f"{name} is not in Q-Core's basis"
        for block in getattr(inst.operation, "blocks", ()):
            _assert_in_m21_basis(block)


def write_m21():
    import numpy as np
    from qiskit.quantum_info import Pauli

    def pairs(rho):
        return [[float(z.real), float(z.imag)] for z in np.asarray(rho).reshape(-1)]

    rng = np.random.default_rng(21)
    cases = []
    for name, qc, written, values, spec, on_aer in m21_cases():
        _assert_in_m21_basis(qc)
        nm = rules_noise_model(spec) if spec is not None else None
        finals, dropped, paths = control_flow_tree(qc, spec, nm)
        if on_aer:
            fixed = check_control_flow_against_aer(name, qc, nm, finals)
            note = f"Aer run: {fixed} shot states checked to 1e-10"
        else:
            note = "not runnable on Aer"
        if spec is None:
            check_m21_closed_forms(name, qc, finals)
        average = sum(e[1] for e in finals.values())
        n = qc.num_qubits
        expectations = [{"label": label, "value": float(np.real(np.trace(average @ Pauli(label).to_matrix())))}
                        for label in density_matrix_labels(n, rng)]
        cases.append({
            "name": name, "num_qubits": n, "num_clbits": qc.num_clbits,
            "qasm": qasm3.dumps(written), "values": values, "noise": spec, "aer": on_aer,
            "probabilities": {k: float(e[0]) for k, e in sorted(finals.items())},
            "dropped": float(dropped), "paths": paths,
            "density_matrix": pairs(average), "expectations": expectations,
        })
        print(f"  {name}: {paths} paths, dropped {dropped:.2e}, {note}")
    generator = dict(GENERATOR, method="outcome tree as M15's: gate segments (resets included) run on "
                                       "AerSimulator(method='density_matrix') from set_density_matrix, "
                                       "each measurement split into its outcomes and, with a readout error, "
                                       "its recorded values; a for_loop with a loop parameter runs its body "
                                       "bound to each value of its range in turn; the classical state is "
                                       "tracked by the independent Python evaluator with the rules of "
                                       "docs/classical-extensions.md D2 (Float as IEEE binary64, a division "
                                       "by zero giving +-inf or NaN, Float -> Uint truncating toward zero, "
                                       "Index reading bit k from the least significant); paths at absolute "
                                       f"probability <= {M12_NEGLIGIBLE_PATH} dropped, their total in "
                                       "'dropped'. probabilities of the final clbit string (highest clbit "
                                       "first), density_matrix the outcome-averaged state, row-major as "
                                       "[re, im] pairs, expectations Tr(rho P) of it. 'qasm' is the circuit "
                                       "as written (with its input parameters), 'values' the inputs bound "
                                       "for the run in declaration order. Cases with 'aer': true are also "
                                       f"run on Aer ({M12_SHOTS} shots: counts 5 sigma, mean shot state "
                                       "0.02, per-shot and conditional=True states 1e-10); the others use "
                                       "Float or Index, which Aer 0.17.2 cannot run, and are checked against "
                                       "closed forms, M15's and M12's twins or hand constants; the noiseless "
                                       "loop cases also against their unrolled circuits")
    OUT_M21.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} M21 cases to {OUT_M21}")


# ---------------------------------------------------------------- M13: variational, Trotter and QPE

M13_QPE_SHOTS = 4096
M13_QPE_SEED = 1234


def _aer_expectation(qc, op):
    """Exact ⟨O⟩ of a bound circuit via Aer's save_expectation_value instruction."""
    sim = AerSimulator(method="statevector")
    run = qc.copy()
    run.save_expectation_value(op, list(range(run.num_qubits)), label="expval")
    result = sim.run(transpile(run, sim, optimization_level=0)).result()
    return float(result.data()["expval"])


def _m13_gradient_cases():
    """Parametric circuits in Q-Core's basis with shared parameters, non-unit coefficients,
    Phase/CP angles, multi-qubit entanglement and multi-term observables."""
    cases = []

    a, b = Parameter("a"), Parameter("b")
    qc1 = QuantumCircuit(1)
    qc1.ry(a, 0)
    qc1.rx(b, 0)
    cases.append((
        "single_qubit_ry_rx",
        qc1,
        {"a": 0.73, "b": -0.41},
        [("Z", 1.0), ("X", -0.5), ("Y", 0.3)],
    ))

    a, b = Parameter("a"), Parameter("b")
    qc2 = QuantumCircuit(2)
    qc2.ry(2 * a, 0)
    qc2.cx(0, 1)
    qc2.rz(-0.5 * a, 1)
    qc2.rx(b, 0)
    qc2.ry(1.5 * b, 1)
    qc2.cx(1, 0)
    qc2.rz(0.7, 0)
    cases.append((
        "shared_and_scaled_n2",
        qc2,
        {"a": 0.42, "b": -0.65},
        [("ZZ", 0.8), ("XI", -0.6), ("IY", 0.4), ("II", 0.25)],
    ))

    theta, phi = Parameter("theta"), Parameter("phi")
    qc3 = QuantumCircuit(2)
    qc3.h(0)
    qc3.ry(0.7, 1)
    qc3.p(theta, 0)
    qc3.cp(phi, 0, 1)
    qc3.p(-0.5 * phi, 1)
    qc3.cp(2 * theta, 1, 0)
    qc3.ry(0.9, 0)
    qc3.rx(-0.4, 1)
    cases.append((
        "phase_and_cp_n2",
        qc3,
        {"theta": 0.55, "phi": -0.83},
        [("XX", 1.0), ("YZ", -0.7), ("ZI", 0.5)],
    ))

    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    qc4 = QuantumCircuit(3)
    qc4.ry(a, 0)
    qc4.ry(-1.5 * b, 1)
    qc4.h(2)
    qc4.cx(0, 1)
    qc4.cp(c, 1, 2)
    qc4.rz(2 * a, 2)
    qc4.cz(0, 2)
    qc4.p(0.5 * c, 0)
    qc4.rx(-0.75 * b, 1)
    qc4.cx(2, 0)
    qc4.ry(0.6, 2)
    cases.append((
        "entangled_n3_multi_term",
        qc4,
        {"a": 0.31, "b": 0.87, "c": -0.49},
        [("XYZ", 0.9), ("ZZI", -0.5), ("IXZ", 0.65), ("YII", -0.35), ("III", 0.4)],
    ))

    t0, t1, t2, t3 = Parameter("t0"), Parameter("t1"), Parameter("t2"), Parameter("t3")
    qc5 = QuantumCircuit(4)
    qc5.ry(t0, 0)
    qc5.ry(t1, 1)
    qc5.ry(t2, 2)
    qc5.ry(t3, 3)
    qc5.cx(0, 1)
    qc5.cx(1, 2)
    qc5.cx(2, 3)
    qc5.rz(-0.5 * t0, 1)
    qc5.cp(1.5 * t1, 0, 2)
    qc5.p(2 * t2, 3)
    qc5.rx(-t3, 0)
    qc5.cx(3, 0)
    qc5.ry(0.5 * t3, 2)
    qc5.rz(t1, 3)
    qc5.ry(0.4, 1)
    cases.append((
        "entangled_n4_vqe_like",
        qc5,
        {"t0": 0.61, "t1": -0.37, "t2": 0.92, "t3": -0.54},
        [("ZZZZ", 0.7), ("XXII", -0.45), ("IIYY", 0.55), ("ZIXI", -0.3), ("IIII", 0.15)],
    ))

    return cases


def _m13_trotter_cases():
    """(name, prep_circuit, terms, time, time_is_param, steps, order)."""
    prep2 = QuantumCircuit(2)
    prep2.ry(0.7, 0)
    prep2.rz(0.4, 0)
    prep2.h(1)
    prep2.cx(0, 1)
    prep2.ry(-0.5, 1)

    prep3 = QuantumCircuit(3)
    prep3.ry(0.6, 0)
    prep3.h(1)
    prep3.ry(-0.8, 2)
    prep3.cx(0, 1)
    prep3.rz(0.5, 1)
    prep3.cx(1, 2)

    h2 = [("XX", 0.5), ("ZI", 0.3), ("IY", -0.2), ("II", 0.7)]
    h3_no_id = [("XXI", 0.45), ("IYY", -0.35), ("ZIZ", 0.6), ("IXZ", -0.25), ("YII", 0.5)]
    h3_with_id = [("XXI", 0.45), ("IYY", -0.35), ("ZIZ", 0.6), ("IXZ", -0.25), ("III", 0.4)]

    return [
        ("n2_lie_r1", prep2, h2, 0.8, False, 1, 1),
        ("n2_lie_r3", prep2, h2, 0.8, False, 3, 1),
        ("n2_suzuki2_r1", prep2, h2, 0.8, False, 1, 2),
        ("n2_suzuki2_r3_param_time", prep2, h2, 0.8, True, 3, 2),
        ("n3_lie_r1", prep3, h3_no_id, 0.65, False, 1, 1),
        ("n3_suzuki2_r3_param_time", prep3, h3_with_id, 0.65, True, 3, 2),
    ]


def _trotter_product_state(psi0, terms, time, steps, order):
    """Apply the explicit Lie or second-order Suzuki product formula (terms in operator
    order, global phase included) to state vector `psi0`."""
    import numpy as np
    from qiskit.quantum_info import Pauli
    from scipy.linalg import expm

    mats = [(c, Pauli(label).to_matrix()) for label, c in terms]
    dt = time / steps
    psi = np.array(psi0, dtype=complex, copy=True)
    if order == 1:
        step_ops = [expm(-1j * c * m * dt) for c, m in mats]
    elif order == 2:
        half = [expm(-1j * c * m * (dt / 2.0)) for c, m in mats[:-1]]
        last = expm(-1j * mats[-1][0] * mats[-1][1] * dt)
        step_ops = half + [last] + list(reversed(half))
    else:
        raise ValueError(f"unsupported Trotter order {order}")
    for _ in range(steps):
        for u in step_ops:
            psi = u @ psi
    return psi


def _m13_qpe_cases():
    """(name, num_evaluation, unitary_circuit, prep_circuit)."""
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import LieTrotter

    u_exact = QuantumCircuit(1)
    u_exact.p(2.0 * math.pi * 0.375, 0)
    prep_one = QuantumCircuit(1)
    prep_one.x(0)

    u_inexact = QuantumCircuit(1)
    u_inexact.p(2.0 * math.pi * 0.3, 0)

    prep_super = QuantumCircuit(1)
    prep_super.ry(1.2, 0)

    u_two = QuantumCircuit(2)
    u_two.rz(0.7, 0)
    u_two.cx(0, 1)
    u_two.p(1.3, 1)
    u_two.cx(0, 1)
    u_two.rz(-0.4, 1)
    prep_two = QuantumCircuit(2)
    prep_two.ry(0.8, 0)
    prep_two.h(1)

    h_qpe = SparsePauliOp.from_list([("XX", 0.5), ("ZI", 0.3), ("IY", -0.2)])
    evo = QuantumCircuit(2)
    evo.append(PauliEvolutionGate(h_qpe, 0.4, synthesis=LieTrotter(reps=1)), [0, 1])
    u_trotter = transpile(evo, basis_gates=QCORE_BASIS, optimization_level=0, seed_transpiler=1)
    prep_trotter = QuantumCircuit(2)
    prep_trotter.ry(0.6, 0)
    prep_trotter.rx(0.9, 1)

    return [
        ("phase_exact_0375_m3", 3, u_exact, prep_one),
        ("phase_inexact_03_m4", 4, u_inexact, prep_one),
        ("phase_superposition_0375_m3", 3, u_exact, prep_super),
        ("two_qubit_rz_cx_p_m3", 3, u_two, prep_two),
        ("trotter_step_m3", 3, u_trotter, prep_trotter),
    ]


def write_m13():
    import numpy as np
    from qiskit.circuit import ParameterExpression
    from qiskit.circuit.library import PauliEvolutionGate, phase_estimation
    from qiskit.quantum_info import Pauli
    from qiskit.synthesis import LieTrotter, SuzukiTrotter
    from scipy.linalg import expm

    # 1) Gradients
    gradients = []
    for name, qc, val_map, terms in _m13_gradient_cases():
        _assert_in_basis(qc)
        qasm = qasm3.dumps(qc)
        param_names = re.findall(
            r"^input\s+float\[64\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", qasm, flags=re.MULTILINE
        )
        assert len(param_names) == qc.num_parameters and set(param_names) == {
            p.name for p in qc.parameters
        }, (name, param_names)
        values = [float(val_map[pname]) for pname in param_names]
        param_by_name = {p.name: p for p in qc.parameters}
        binding = {param_by_name[pname]: v for pname, v in zip(param_names, values)}
        bound = qc.assign_parameters(binding)
        op = SparsePauliOp.from_list(terms)
        value = _aer_expectation(bound, op)
        sv_val = float(Statevector(bound).expectation_value(op).real)
        assert abs(value - sv_val) < 1e-12, f"{name}: Aer {value} vs Statevector {sv_val}"

        grad_by_name = {pname: 0.0 for pname in param_names}
        for k, inst in enumerate(qc.data):
            if not inst.operation.params:
                continue
            assert len(inst.operation.params) == 1, f"{name}: multi-angle op {inst.operation.name}"
            expr = inst.operation.params[0]
            if not isinstance(expr, ParameterExpression) or not expr.parameters:
                continue
            bound_angle = float(bound.data[k].operation.params[0])
            qc_plus = bound.copy()
            op_plus = qc_plus.data[k].operation.copy()
            op_plus.params = [bound_angle + math.pi / 2.0]
            qc_plus.data[k] = qc_plus.data[k].replace(operation=op_plus)
            qc_minus = bound.copy()
            op_minus = qc_minus.data[k].operation.copy()
            op_minus.params = [bound_angle - math.pi / 2.0]
            qc_minus.data[k] = qc_minus.data[k].replace(operation=op_minus)
            shift = (_aer_expectation(qc_plus, op) - _aer_expectation(qc_minus, op)) / 2.0
            for param in expr.parameters:
                d = expr.gradient(param)
                assert not (isinstance(d, ParameterExpression) and d.parameters), (name, expr, param)
                grad_by_name[param.name] += float(d) * shift
        gradient = [grad_by_name[pname] for pname in param_names]

        # Guard: central finite difference (step 1e-5) within 1e-6.
        eps = 1e-5
        for i, pname in enumerate(param_names):
            p = param_by_name[pname]
            b_plus = dict(binding)
            b_plus[p] = values[i] + eps
            b_minus = dict(binding)
            b_minus[p] = values[i] - eps
            fd = (_aer_expectation(qc.assign_parameters(b_plus), op)
                  - _aer_expectation(qc.assign_parameters(b_minus), op)) / (2.0 * eps)
            assert abs(fd - gradient[i]) < 1e-6, (
                f"{name}[{pname}]: parameter-shift {gradient[i]} vs finite-diff {fd}"
            )

        gradients.append({
            "name": name,
            "num_qubits": qc.num_qubits,
            "qasm": qasm,
            "param_names": param_names,
            "values": values,
            "terms": [[label, float(coeff)] for label, coeff in terms],
            "value": value,
            "gradient": gradient,
        })

    # 2) Trotter
    trotter = []
    max_diff_from_exact = 0.0
    for name, prep, terms, time, time_is_param, steps, order in _m13_trotter_cases():
        _assert_in_basis(prep)
        n = prep.num_qubits
        H = SparsePauliOp.from_list(terms)
        synth = LieTrotter(reps=steps) if order == 1 else SuzukiTrotter(order=2, reps=steps)
        t_param = Parameter("t") if time_is_param else None
        evo = PauliEvolutionGate(H, time=t_param if time_is_param else time, synthesis=synth)
        qc = prep.copy()
        qc.append(evo, list(range(n)))
        if time_is_param:
            qc = qc.assign_parameters({t_param: time})
        sv = np.asarray(statevector(qc))

        # Guard (a): Aer state matches the explicit product formula (global phase included).
        psi0 = np.asarray(statevector(prep))
        psi_prod = _trotter_product_state(psi0, terms, time, steps, order)
        diff_prod = float(np.max(np.abs(sv - psi_prod)))
        assert diff_prod < 1e-12, f"{name}: Aer state vs product formula diff {diff_prod}"

        # Guard (b): track separation from the exact exponential expm(-i H t).
        h_mat = sum(c * Pauli(label).to_matrix() for label, c in terms)
        psi_exact = expm(-1j * h_mat * time) @ psi0
        max_diff_from_exact = max(max_diff_from_exact, float(np.max(np.abs(sv - psi_exact))))

        identity_coeff = float(sum(c for label, c in terms if set(label) == {"I"}))
        trotter.append({
            "name": name,
            "num_qubits": n,
            "terms": [[label, float(coeff)] for label, coeff in terms],
            "time": float(time),
            "time_is_param": bool(time_is_param),
            "steps": steps,
            "order": order,
            "identity_coeff": identity_coeff,
            "prep_qasm": qasm3.dumps(prep),
            "amplitudes": [[float(a.real), float(a.imag)] for a in sv],
        })
    assert max_diff_from_exact > 1e-6, (
        f"Trotter cases did not separate from exact expm(-iHt): max diff {max_diff_from_exact}"
    )

    # 3) QPE
    qpe = []
    sim = AerSimulator(method="statevector")
    for name, m, u_qc, prep_qc in _m13_qpe_cases():
        _assert_in_basis(u_qc)
        _assert_in_basis(prep_qc)
        assert abs(float(u_qc.global_phase)) < 1e-12, (
            f"{name}: unitary has non-zero global_phase {u_qc.global_phase}"
        )
        n_t = u_qc.num_qubits
        full = QuantumCircuit(m + n_t)
        full.compose(prep_qc, qubits=list(range(m, m + n_t)), inplace=True)
        full.compose(phase_estimation(m, u_qc), qubits=list(range(m + n_t)), inplace=True)

        sv = np.asarray(statevector(full))
        probs_arr = np.abs(sv) ** 2
        eval_mask = (1 << m) - 1
        marginal = {}
        for idx, p in enumerate(probs_arr):
            key = format(idx & eval_mask, f"0{m}b")
            marginal[key] = marginal.get(key, 0.0) + float(p)
        probabilities = {k: p for k, p in sorted(marginal.items()) if p > 1e-15}
        assert abs(sum(probabilities.values()) - 1.0) < 1e-12, (
            f"{name}: probabilities sum to {sum(probabilities.values())}"
        )

        measured = QuantumCircuit(m + n_t, m)
        measured.compose(full, qubits=list(range(m + n_t)), inplace=True)
        measured.measure(list(range(m)), list(range(m)))
        raw_counts = sim.run(
            transpile(measured, sim, optimization_level=0),
            shots=M13_QPE_SHOTS,
            seed_simulator=M13_QPE_SEED,
        ).result().get_counts()
        counts = {k: int(v) for k, v in sorted(raw_counts.items())}

        for k in set(counts) | set(probabilities):
            p = probabilities.get(k, 0.0)
            sigma = math.sqrt(p * (1.0 - p) / M13_QPE_SHOTS)
            assert abs(counts.get(k, 0) / M13_QPE_SHOTS - p) <= 5.0 * sigma + 1e-9, (
                f"{name}: {k} count {counts.get(k, 0)}/{M13_QPE_SHOTS} vs p={p}"
            )
        if name == "phase_exact_0375_m3":
            assert len(probabilities) == 1 and probabilities.get("110", 0.0) >= 1.0 - 1e-12, (
                f"{name}: expected single outcome '110' (6, MSB=q0), got {probabilities}"
            )

        qpe.append({
            "name": name,
            "num_evaluation": m,
            "num_target": n_t,
            "unitary_qasm": qasm3.dumps(u_qc),
            "prep_qasm": qasm3.dumps(prep_qc),
            "probabilities": probabilities,
            "counts": counts,
            "shots": M13_QPE_SHOTS,
            "seed": M13_QPE_SEED,
        })

    generator = dict(
        GENERATOR,
        method=(
            "AerSimulator(method='statevector') with transpile optimization_level=0: "
            "gradients via exact parameter-shift with save_expectation_value (checked against "
            "central finite differences at 1e-5 within 1e-6 and Statevector within 1e-12); "
            "Trotter via PauliEvolutionGate with LieTrotter / SuzukiTrotter(order=2) (checked "
            "against the explicit product formula within 1e-12, global phase included, and "
            "separated from exact expm(-iHt)); QPE via qiskit.circuit.library.phase_estimation "
            f"with exact evaluation-register marginals and {M13_QPE_SHOTS}-shot counts "
            f"(seed_simulator={M13_QPE_SEED}, checked within 5σ)"
        ),
    )
    payload = {
        "generator": generator,
        "gradients": gradients,
        "trotter": trotter,
        "qpe": qpe,
    }
    OUT_M13.write_text(json.dumps(payload, indent=1) + "\n")
    print(
        f"wrote {len(gradients)} gradient, {len(trotter)} Trotter and "
        f"{len(qpe)} QPE cases to {OUT_M13}"
    )


# ---------------------------------------------------------------- M23: second order, Suzuki, IPE

OUT_M23 = FIXTURES / "m23_variational_extensions.json"
M23_SHOTS = 4096
M23_SEED = 2323
# Regularisation of the stored natural-gradient direction, (g + εI) x = ∇⟨O⟩.
M23_REGULARIZATION = 1e-3


def _m23_param_order(name, qc):
    """Parameter names in the order of Qiskit's qasm3 `input` declarations (Q-Core's
    parameter indices when it parses the text)."""
    qasm = qasm3.dumps(qc)
    names = re.findall(
        r"^input\s+float\[64\]\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", qasm, flags=re.MULTILINE
    )
    assert len(names) == qc.num_parameters and set(names) == {p.name for p in qc.parameters}, (
        name, names
    )
    return qasm, names


def _m23_occurrences(name, qc, bound):
    """Every parametric op of `qc` as (data index, bound angle, {parameter name: coeff})."""
    from qiskit.circuit import ParameterExpression

    occurrences = []
    for k, inst in enumerate(qc.data):
        if not inst.operation.params:
            continue
        assert len(inst.operation.params) == 1, f"{name}: multi-angle op {inst.operation.name}"
        expr = inst.operation.params[0]
        if not isinstance(expr, ParameterExpression) or not expr.parameters:
            continue
        coeffs = {}
        for param in expr.parameters:
            d = expr.gradient(param)
            assert not (isinstance(d, ParameterExpression) and d.parameters), (name, expr, param)
            coeffs[param.name] = float(d)
        occurrences.append((k, float(bound.data[k].operation.params[0]), coeffs))
    return occurrences


def _m23_shifted(bound, shifts):
    """`bound` with the angle of op `k` moved by `delta`, for every (k, delta) in `shifts`."""
    qc = bound.copy()
    for k, delta in shifts:
        op = qc.data[k].operation.copy()
        op.params = [float(op.params[0]) + delta]
        qc.data[k] = qc.data[k].replace(operation=op)
    return qc


def _m23_hessian_cases():
    """The M13 gradient circuits plus one parameter used three times with different
    coefficients (Ry, Rz and a controlled phase)."""
    cases = list(_m13_gradient_cases())
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(2)
    qc.ry(a, 0)
    qc.h(1)
    qc.cx(0, 1)
    qc.rz(-0.5 * a, 1)
    qc.rx(b, 0)
    qc.cp(2 * a, 0, 1)
    qc.ry(0.3, 1)
    cases.append((
        "triple_use_n2",
        qc,
        {"a": 0.58, "b": -0.27},
        [("ZX", 0.75), ("YI", -0.4), ("IZ", 0.55)],
    ))
    return cases


def _m23_generator(op_name, angle_qubits):
    """The generator G of a parametric op, U(θ) = e^{-iθG}, as a matrix on its qubits
    (docs/variational.md, D1)."""
    import numpy as np

    if op_name == "rx":
        return np.array([[0, 1], [1, 0]], dtype=complex) / 2.0
    if op_name == "ry":
        return np.array([[0, -1j], [1j, 0]], dtype=complex) / 2.0
    if op_name == "rz":
        return np.array([[1, 0], [0, -1]], dtype=complex) / 2.0
    if op_name in ("p", "cp", "mcphase"):
        dim = 2 ** angle_qubits
        g = np.zeros((dim, dim), dtype=complex)
        g[dim - 1, dim - 1] = -1.0
        return g
    raise ValueError(f"no generator for {op_name}")


def _m23_derivative_state(bound, k):
    """∂ψ/∂θ_k for op `k` of `bound`: the prefix up to and including op k, then −iG_k,
    then the rest of the circuit, all with Qiskit's Statevector (no Aer, no Q-Core)."""
    from qiskit.quantum_info import Operator

    n = bound.num_qubits
    prefix = QuantumCircuit(n)
    suffix = QuantumCircuit(n)
    for i, inst in enumerate(bound.data):
        (prefix if i <= k else suffix).append(inst)
    inst = bound.data[k]
    qargs = [bound.find_bit(q).index for q in inst.qubits]
    g = _m23_generator(inst.operation.name, len(qargs))
    psi = Statevector(prefix).evolve(Operator(-1j * g), qargs)
    return psi.evolve(suffix).data


def _m23_suzuki_state(psi0, terms, time, steps, order):
    """Apply Suzuki's recursion (order 2k from 2k−2, weights u = 1/(4 − 4^{1/(2k−1)})) over
    M13's second-order step, terms in operator order, global phase included."""
    import numpy as np
    from qiskit.quantum_info import Pauli
    from scipy.linalg import expm

    mats = [(c, Pauli(label).to_matrix()) for label, c in terms]

    def s2(tau):
        u = np.eye(len(psi0), dtype=complex)
        seq = [(c, m, tau / 2.0) for c, m in mats[:-1]]
        seq += [(mats[-1][0], mats[-1][1], tau)]
        seq += [(c, m, tau / 2.0) for c, m in reversed(mats[:-1])]
        for c, m, t in seq:
            u = expm(-1j * c * m * t) @ u
        return u

    def s(k, tau):
        if k == 2:
            return s2(tau)
        w = 1.0 / (4.0 - 4.0 ** (1.0 / (k - 1)))
        outer = s(k - 2, w * tau)
        inner = s(k - 2, (1.0 - 4.0 * w) * tau)
        return outer @ outer @ inner @ outer @ outer

    step = s(order, time / steps)
    psi = np.array(psi0, dtype=complex, copy=True)
    for _ in range(steps):
        psi = step @ psi
    return psi


def _m23_suzuki_cases():
    """(name, prep_circuit, terms, time, time_is_param, steps, order)."""
    prep2 = QuantumCircuit(2)
    prep2.ry(0.7, 0)
    prep2.rz(0.4, 0)
    prep2.h(1)
    prep2.cx(0, 1)
    prep2.ry(-0.5, 1)

    prep3 = QuantumCircuit(3)
    prep3.ry(0.6, 0)
    prep3.h(1)
    prep3.ry(-0.8, 2)
    prep3.cx(0, 1)
    prep3.rz(0.5, 1)
    prep3.cx(1, 2)

    h2 = [("XX", 0.5), ("ZI", 0.3), ("IY", -0.2), ("II", 0.7)]
    h3_with_id = [("XXI", 0.45), ("IYY", -0.35), ("ZIZ", 0.6), ("IXZ", -0.25), ("III", 0.4)]

    return [
        ("n2_suzuki4_r1", prep2, h2, 0.8, False, 1, 4),
        ("n2_suzuki4_r3_param_time", prep2, h2, 0.8, True, 3, 4),
        ("n2_suzuki6_r1", prep2, h2, 0.8, False, 1, 6),
        ("n3_suzuki4_r3", prep3, h3_with_id, 0.65, False, 3, 4),
        ("n3_suzuki6_r1_param_time", prep3, h3_with_id, 0.65, True, 1, 6),
    ]


def m23_ipe_circuit(m, unitary, prep):
    """Iterative phase estimation (docs/variational-extensions.md, D6), built with Qiskit:
    qubit 0 is the ancilla, the target register follows; iteration i = m..1 estimates digit
    b_i of φ = 0.b_1…b_m into clbit i−1 (QPE's layout), corrected by the bits l > i already
    measured, with the controlled U^{2^{i−1}} as 2^{i−1} controlled copies of `unitary`."""
    n_t = unitary.num_qubits
    qc = QuantumCircuit(1 + n_t, m)
    targets = list(range(1, 1 + n_t))
    qc.compose(prep, qubits=targets, inplace=True)
    controlled = unitary.to_gate().control(1)
    for i in range(m, 0, -1):
        qc.h(0)
        for _ in range(2 ** (i - 1)):
            qc.append(controlled, [0] + targets)
        for l in range(i + 1, m + 1):
            with qc.if_test((qc.clbits[l - 1], 1)):
                qc.p(-2.0 * math.pi / 2 ** (l - i + 1), 0)
        qc.h(0)
        qc.measure(0, i - 1)
        if i > 1:
            qc.reset(0)
    return qc


def _m23_qpe_marginals(m, unitary, prep):
    """Exact evaluation-register probabilities of qiskit.circuit.library.phase_estimation
    (M13 layout), keyed as counts."""
    import numpy as np
    from qiskit.circuit.library import phase_estimation

    n_t = unitary.num_qubits
    full = QuantumCircuit(m + n_t)
    full.compose(prep, qubits=list(range(m, m + n_t)), inplace=True)
    full.compose(phase_estimation(m, unitary), qubits=list(range(m + n_t)), inplace=True)
    probs = np.abs(np.asarray(statevector(full))) ** 2
    marginal = {}
    for idx, p in enumerate(probs):
        key = format(idx & ((1 << m) - 1), f"0{m}b")
        marginal[key] = marginal.get(key, 0.0) + float(p)
    return {k: p for k, p in marginal.items() if p > 1e-15}


def write_m23():
    import numpy as np
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import Pauli
    from qiskit.synthesis import SuzukiTrotter
    from scipy.linalg import expm

    # 1) Hessians and metric tensors (the same circuits)
    hessians = []
    metrics = []
    for name, qc, val_map, terms in _m23_hessian_cases():
        _assert_in_basis(qc)
        qasm, names = _m23_param_order(name, qc)
        values = [float(val_map[p]) for p in names]
        by_name = {p.name: p for p in qc.parameters}
        binding = {by_name[p]: v for p, v in zip(names, values)}
        bound = qc.assign_parameters(binding)
        op = SparsePauliOp.from_list(terms)
        occ = _m23_occurrences(name, qc, bound)
        num = len(names)
        index = {p: i for i, p in enumerate(names)}

        def expect(shifts):
            return _aer_expectation(_m23_shifted(bound, shifts), op)

        value = expect([])
        e0 = value
        # Gradient by the first-order rule, Hessian by the second-order rule, per occurrence.
        gradient = [0.0] * num
        for k, _, coeffs in occ:
            d = (expect([(k, math.pi / 2)]) - expect([(k, -math.pi / 2)])) / 2.0
            for p, c in coeffs.items():
                gradient[index[p]] += c * d
        h_occ = np.zeros((len(occ), len(occ)))
        for j, (kj, _, _) in enumerate(occ):
            h_occ[j, j] = (expect([(kj, math.pi)]) - e0) / 2.0
            for jj in range(j + 1, len(occ)):
                kk = occ[jj][0]
                h = (expect([(kj, math.pi / 2), (kk, math.pi / 2)])
                     - expect([(kj, math.pi / 2), (kk, -math.pi / 2)])
                     - expect([(kj, -math.pi / 2), (kk, math.pi / 2)])
                     + expect([(kj, -math.pi / 2), (kk, -math.pi / 2)])) / 4.0
                h_occ[j, jj] = h_occ[jj, j] = h
        hessian = np.zeros((num, num))
        for j, (_, _, cj) in enumerate(occ):
            for jj, (_, _, ck) in enumerate(occ):
                for pa, ca in cj.items():
                    for pb, cb in ck.items():
                        hessian[index[pa], index[pb]] += ca * cb * h_occ[j, jj]

        # Guard: four-point finite difference of ⟨O⟩ in the parameters (step 1e-4).
        eps = 1e-4

        def at(delta):
            b = {by_name[p]: values[i] + delta[i] for i, p in enumerate(names)}
            return _aer_expectation(qc.assign_parameters(b), op)

        for a in range(num):
            for b in range(num):
                def shifted(sa, sb):
                    delta = [0.0] * num
                    delta[a] += sa * eps
                    delta[b] += sb * eps
                    return at(delta)
                fd = (shifted(1, 1) - shifted(1, -1) - shifted(-1, 1) + shifted(-1, -1)) / (4 * eps * eps)
                assert abs(fd - hessian[a, b]) < 1e-6, (
                    f"{name}[{a},{b}]: shift-rule Hessian {hessian[a, b]} vs finite-diff {fd}"
                )
        assert float(np.max(np.abs(hessian - hessian.T))) < 1e-12, f"{name}: Hessian not symmetric"

        # Metric tensor from derivative states.
        psi = Statevector(bound).data
        dpsi = [_m23_derivative_state(bound, k) for k, _, _ in occ]
        g_occ = np.zeros((len(occ), len(occ)))
        for j in range(len(occ)):
            for jj in range(len(occ)):
                g_occ[j, jj] = float(np.real(np.vdot(dpsi[j], dpsi[jj])
                                             - np.vdot(dpsi[j], psi) * np.vdot(psi, dpsi[jj])))
        metric = np.zeros((num, num))
        for j, (_, _, cj) in enumerate(occ):
            for jj, (_, _, ck) in enumerate(occ):
                for pa, ca in cj.items():
                    for pb, cb in ck.items():
                        metric[index[pa], index[pb]] += ca * cb * g_occ[j, jj]
        assert float(np.max(np.abs(metric - metric.T))) < 1e-12, f"{name}: metric not symmetric"
        assert float(np.min(np.linalg.eigvalsh(metric))) > -1e-12, f"{name}: metric not PSD"

        # Guard: the Hessian of the fidelity |⟨ψ(v)|ψ(v+δ)⟩|² at δ = 0 is −2g.
        def fidelity(delta):
            b = {by_name[p]: values[i] + delta[i] for i, p in enumerate(names)}
            return abs(np.vdot(psi, Statevector(qc.assign_parameters(b)).data)) ** 2

        for a in range(num):
            for b in range(num):
                def f(sa, sb):
                    delta = [0.0] * num
                    delta[a] += sa * eps
                    delta[b] += sb * eps
                    return fidelity(delta)
                fd = (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / (4 * eps * eps)
                assert abs(fd + 2.0 * metric[a, b]) < 1e-6, (
                    f"{name}[{a},{b}]: metric {metric[a, b]} vs fidelity Hessian {fd}"
                )

        direction = np.linalg.solve(metric + M23_REGULARIZATION * np.eye(num), np.asarray(gradient))

        common = {
            "name": name,
            "num_qubits": qc.num_qubits,
            "qasm": qasm,
            "param_names": names,
            "values": values,
        }
        hessians.append(dict(
            common,
            terms=[[label, float(c)] for label, c in terms],
            value=value,
            gradient=gradient,
            hessian=[[float(x) for x in row] for row in hessian],
        ))
        metrics.append(dict(
            common,
            terms=[[label, float(c)] for label, c in terms],
            metric=[[float(x) for x in row] for row in metric],
            regularization=M23_REGULARIZATION,
            natural_gradient=[float(x) for x in direction],
        ))

    # 2) Suzuki orders 4 and 6
    suzuki = []
    for name, prep, terms, time, time_is_param, steps, order in _m23_suzuki_cases():
        _assert_in_basis(prep)
        n = prep.num_qubits
        H = SparsePauliOp.from_list(terms)
        t_param = Parameter("t") if time_is_param else None
        evo = PauliEvolutionGate(H, time=t_param if time_is_param else time,
                                 synthesis=SuzukiTrotter(order=order, reps=steps))
        qc = prep.copy()
        qc.append(evo, list(range(n)))
        if time_is_param:
            qc = qc.assign_parameters({t_param: time})
        sv = np.asarray(statevector(qc))

        psi0 = np.asarray(statevector(prep))
        diff = float(np.max(np.abs(sv - _m23_suzuki_state(psi0, terms, time, steps, order))))
        assert diff < 1e-12, f"{name}: Aer state vs Suzuki recursion diff {diff}"
        # The order shows: closer to expm(-iHt) than the second-order formula, and distinct.
        h_mat = sum(c * Pauli(label).to_matrix() for label, c in terms)
        exact = expm(-1j * h_mat * time) @ psi0
        second = _trotter_product_state(psi0, terms, time, steps, 2)
        err, err2 = float(np.max(np.abs(sv - exact))), float(np.max(np.abs(second - exact)))
        assert err < err2 / 10 and float(np.max(np.abs(sv - second))) > 1e-6, (
            f"{name}: order {order} error {err} vs order 2 error {err2}"
        )

        suzuki.append({
            "name": name,
            "num_qubits": n,
            "terms": [[label, float(c)] for label, c in terms],
            "time": float(time),
            "time_is_param": bool(time_is_param),
            "steps": steps,
            "order": order,
            "identity_coeff": float(sum(c for label, c in terms if set(label) == {"I"})),
            "prep_qasm": qasm3.dumps(prep),
            "amplitudes": [[float(a.real), float(a.imag)] for a in sv],
        })

    # 3) Iterative phase estimation (the M13 QPE unitaries and preparations)
    ipe = []
    sim = AerSimulator(method="statevector")
    for name, m, u_qc, prep_qc in _m13_qpe_cases():
        _assert_in_basis(u_qc)
        _assert_in_basis(prep_qc)
        assert abs(float(u_qc.global_phase)) < 1e-12, f"{name}: unitary has a global phase"
        tqc = to_qcore_basis(m23_ipe_circuit(m, u_qc, prep_qc))
        probabilities, average = twin_reference(tqc, None, None)
        check_against_aer(f"ipe_{name}", tqc, None, probabilities, average, None)

        qpe = _m23_qpe_marginals(m, u_qc, prep_qc)
        for key in set(qpe) | set(probabilities):
            assert abs(qpe.get(key, 0.0) - probabilities.get(key, 0.0)) < 1e-12, (
                f"{name}: IPE {key} {probabilities.get(key, 0.0)} vs QPE {qpe.get(key, 0.0)}"
            )
        if name == "phase_exact_0375_m3":
            assert probabilities.get("110", 0.0) >= 1.0 - 1e-12, f"{name}: {probabilities}"

        raw = sim.run(transpile(tqc, sim, optimization_level=0), shots=M23_SHOTS,
                      seed_simulator=M23_SEED).result().get_counts()
        counts = {k.replace(" ", ""): int(v) for k, v in sorted(raw.items())}
        for key in set(counts) | set(probabilities):
            p = probabilities.get(key, 0.0)
            sigma = math.sqrt(p * (1.0 - p) / M23_SHOTS)
            assert abs(counts.get(key, 0) / M23_SHOTS - p) <= 5.0 * sigma + 1e-9, (
                f"{name}: {key} count {counts.get(key, 0)}/{M23_SHOTS} vs p={p}"
            )

        ipe.append({
            "name": name,
            "num_bits": m,
            "num_target": u_qc.num_qubits,
            "unitary_qasm": qasm3.dumps(u_qc),
            "prep_qasm": qasm3.dumps(prep_qc),
            "probabilities": {k: p for k, p in sorted(probabilities.items())},
            "counts": counts,
            "shots": M23_SHOTS,
            "seed": M23_SEED,
        })

    generator = dict(
        GENERATOR,
        method=(
            "hessians: second-order parameter-shift over occurrences on exact expectation values "
            "from AerSimulator(method='statevector') save_expectation_value (four-point finite "
            "difference, step 1e-4, within 1e-6); metric: Fubini-Study metric "
            "Re(<d_a psi|d_b psi> - <d_a psi|psi><psi|d_b psi>) from derivative states built with "
            "qiskit.quantum_info.Statevector (prefix, -iG, suffix), checked against the fidelity "
            "Hessian (-2g, within 1e-6), natural_gradient = solve(g + regularization*I, gradient); "
            "suzuki: PauliEvolutionGate with SuzukiTrotter(order=4|6) on Aer's statevector after a "
            "preparation layer (checked against Suzuki's recursion over the second-order step within "
            "1e-12, global phase included, and more accurate than order 2); ipe: one-ancilla "
            "iterative phase estimation with if_test corrections, measure and reset (clbit i-1 holds "
            "binary digit b_i), exact clbit probabilities from the deferred-measurement twin on "
            "AerSimulator(method='density_matrix') (checked against Aer's run of the dynamic circuit "
            f"and key for key against phase_estimation's marginals within 1e-12) and {M23_SHOTS}-shot "
            f"counts (seed_simulator={M23_SEED}, checked within 5σ); powers are 2^j repetitions of "
            "unitary_qasm"
        ),
    )
    payload = {
        "generator": generator,
        "hessians": hessians,
        "metric": metrics,
        "suzuki": suzuki,
        "ipe": ipe,
    }
    OUT_M23.write_text(json.dumps(payload, indent=1) + "\n")
    print(
        f"wrote {len(hessians)} Hessian, {len(metrics)} metric, {len(suzuki)} Suzuki and "
        f"{len(ipe)} IPE cases to {OUT_M23}"
    )


# ---------------------------------------------------------------- M17: amplitude estimation

OUT_M17_AMPLITUDE = FIXTURES / "m17_amplitude.json"
M17_AMPLITUDE_SHOTS = 4096
M17_AMPLITUDE_SEED = 1717


def _m17_amplitude_cases():
    """(name, num_qubits, good states, A, m values)."""
    a_one = QuantumCircuit(1)
    a_one.ry(2.0 * math.pi * 3 / 16 + 0.05, 0)

    a_three = QuantumCircuit(3)
    a_three.ry(0.9, 0)
    a_three.cx(0, 1)
    a_three.ry(1.3, 2)
    a_three.h(1)

    a_two = QuantumCircuit(2)
    a_two.h(0)
    a_two.ry(0.7, 1)
    a_two.cx(0, 1)
    return [
        ("ry_one_qubit", 1, [1], a_one, [3, 4]),
        ("three_qubits_two_good", 3, [2, 5], a_three, [3]),
        ("two_qubits_one_good", 2, [2], a_two, [3, 4]),
    ]


def _m17_oracle(n, good):
    oracle = QuantumCircuit(n)
    for g in good:
        zeros = [q for q in range(n) if not (g >> q) & 1]
        if zeros:
            oracle.x(zeros)
        if n == 1:
            oracle.z(0)
        else:
            oracle.mcp(math.pi, list(range(n - 1)), n - 1)
        if zeros:
            oracle.x(zeros)
    return oracle


def _m17_grover_operator(a_qc, oracle):
    """Q = A (2|0><0| - I) A^dagger chi, with the -1 as an explicit global phase of pi."""
    n = a_qc.num_qubits
    q = QuantumCircuit(n, global_phase=math.pi)
    q.compose(oracle, inplace=True)
    q.compose(a_qc.inverse(), inplace=True)
    q.x(range(n))
    if n == 1:
        q.z(0)
    else:
        q.mcp(math.pi, list(range(n - 1)), n - 1)
    q.x(range(n))
    q.compose(a_qc, inplace=True)
    return q


def write_m17_amplitude():
    import numpy as np
    from qiskit.circuit.library import phase_estimation

    sim = AerSimulator(method="statevector")
    power = []
    estimation = []
    for name, n, good, a_qc, ms in _m17_amplitude_cases():
        a_basis = to_qcore_basis(a_qc)
        oracle_basis = to_qcore_basis(_m17_oracle(n, good))
        _assert_in_basis(a_basis)
        _assert_in_basis(oracle_basis)
        q_qc = _m17_grover_operator(a_qc, _m17_oracle(n, good))

        # Success probability sin^2((2k+1) theta), checked against Aer's own state.
        probabilities = []
        for k in range(4):
            qc = QuantumCircuit(n)
            qc.compose(a_qc, inplace=True)
            for _ in range(k):
                qc.compose(q_qc, inplace=True)
            probs = np.abs(np.asarray(statevector(qc))) ** 2
            probabilities.append([float(p) for p in probs])
            if k == 0:
                a_good = sum(probs[g] for g in good)
                theta = math.asin(math.sqrt(a_good))
            want = math.sin((2 * k + 1) * theta) ** 2
            assert abs(sum(probs[g] for g in good) - want) < 1e-12, (name, k)
        power.append({
            "name": name,
            "num_qubits": n,
            "good": good,
            "a_qasm": qasm3.dumps(a_basis),
            "oracle_qasm": qasm3.dumps(oracle_basis),
            "amplitude": float(a_good),
            "probabilities": probabilities,
        })

        for m in ms:
            full = QuantumCircuit(m + n)
            full.compose(a_qc, qubits=list(range(m, m + n)), inplace=True)
            full.compose(phase_estimation(m, q_qc), qubits=list(range(m + n)), inplace=True)
            probs_arr = np.abs(np.asarray(statevector(full))) ** 2
            marginal = {}
            for idx, p in enumerate(probs_arr):
                key = format(idx & ((1 << m) - 1), f"0{m}b")
                marginal[key] = marginal.get(key, 0.0) + float(p)
            eval_probs = {k: p for k, p in sorted(marginal.items()) if p > 1e-15}
            assert abs(sum(eval_probs.values()) - 1.0) < 1e-12, (name, m)

            measured = QuantumCircuit(m + n, m)
            measured.compose(full, qubits=list(range(m + n)), inplace=True)
            measured.measure(list(range(m)), list(range(m)))
            raw_counts = sim.run(
                transpile(measured, sim, optimization_level=0),
                shots=M17_AMPLITUDE_SHOTS,
                seed_simulator=M17_AMPLITUDE_SEED,
            ).result().get_counts()
            counts = {k: int(v) for k, v in sorted(raw_counts.items())}
            for k in set(counts) | set(eval_probs):
                p = eval_probs.get(k, 0.0)
                sigma = math.sqrt(p * (1.0 - p) / M17_AMPLITUDE_SHOTS)
                assert abs(counts.get(k, 0) / M17_AMPLITUDE_SHOTS - p) <= 5.0 * sigma + 1e-9, (
                    f"{name} m={m}: {k} count {counts.get(k, 0)} vs p={p}"
                )
            estimation.append({
                "name": name,
                "num_evaluation": m,
                "num_qubits": n,
                "good": good,
                "a_qasm": qasm3.dumps(a_basis),
                "oracle_qasm": qasm3.dumps(oracle_basis),
                "probabilities": eval_probs,
                "counts": counts,
                "shots": M17_AMPLITUDE_SHOTS,
                "seed": M17_AMPLITUDE_SEED,
            })

    generator = dict(
        GENERATOR,
        method=(
            "AerSimulator(method='statevector'): Q = A (2|0><0| - I) A^dagger chi built from "
            "qiskit gates with the -1 as global_phase = pi (Q^k success probability checked "
            "against sin^2((2k+1) theta)); estimation via qiskit.circuit.library."
            "phase_estimation(m, Q) after A on the state qubits, with exact evaluation-register "
            f"marginals and {M17_AMPLITUDE_SHOTS}-shot counts "
            f"(seed_simulator={M17_AMPLITUDE_SEED}, checked within 5 sigma)"
        ),
    )
    OUT_M17_AMPLITUDE.write_text(
        json.dumps({"generator": generator, "power": power, "estimation": estimation}, indent=1)
        + "\n"
    )
    print(
        f"wrote {len(power)} Grover-power and {len(estimation)} amplitude-estimation cases "
        f"to {OUT_M17_AMPLITUDE}"
    )


def write_m17_shor():
    import numpy as np
    from qiskit.circuit.library import PermutationGate, UnitaryGate, phase_estimation

    a, n, m, t = 7, 15, 8, 4
    num_qubits = m + t

    # 1) Reference probabilities from Qiskit's library phase_estimation with a permutation UnitaryGate.
    dim = 1 << t
    mat = np.zeros((dim, dim), dtype=complex)
    for y in range(dim):
        y_out = (a * y) % n if y < n else y
        mat[y_out, y] = 1.0
    u_gate = UnitaryGate(mat, label=f"mul_{a}_mod_{n}")

    ref = QuantumCircuit(num_qubits)
    ref.x(m)
    ref.compose(phase_estimation(m, u_gate), qubits=list(range(num_qubits)), inplace=True)

    def eval_marginal(qc):
        sv = np.asarray(statevector(qc))
        probs_arr = np.abs(sv) ** 2
        eval_mask = (1 << m) - 1
        marginal = {}
        for idx, p in enumerate(probs_arr):
            key = format(idx & eval_mask, f"0{m}b")
            marginal[key] = marginal.get(key, 0.0) + float(p)
        probs = {k: p for k, p in sorted(marginal.items()) if p > 1e-15}
        assert abs(sum(probs.values()) - 1.0) < 1e-12, (
            f"probabilities sum to {sum(probs.values())}"
        )
        return probs

    ref_probs = eval_marginal(ref)

    # 2) Independent Gray-code decomposed circuit for controlled modular multiplication + inverse QFT.
    circuit = QuantumCircuit(num_qubits)
    circuit.x(m)
    circuit.h(range(m))

    for j in range(m):
        c = pow(a, 1 << j, n)
        visited = [False] * n
        transpositions = []
        for y0 in range(n):
            if visited[y0]:
                continue
            cycle = []
            cur = y0
            while not visited[cur]:
                visited[cur] = True
                cycle.append(cur)
                cur = (c * cur) % n
            if len(cycle) <= 1:
                continue
            for idx in range(len(cycle) - 2, -1, -1):
                transpositions.append((cycle[idx], cycle[idx + 1]))

        # Verify classically that the transposition product implements y -> c*y mod n (identity >= n).
        for y in range(dim):
            state = y
            for u, v in transpositions:
                if state == u:
                    state = v
                elif state == v:
                    state = u
            expected = (c * y) % n if y < n else y
            assert state == expected, f"j={j}, c={c}, y={y}: got {state}, expected {expected}"

        for u, v in transpositions:
            diff_bits = [b for b in range(t) if ((u ^ v) >> b) & 1]
            ws = [u]
            for b in diff_bits:
                ws.append(ws[-1] ^ (1 << b))
            assert ws[-1] == v
            d = len(diff_bits)
            step_indices = list(range(d)) + list(range(d - 2, -1, -1))
            for idx in step_indices:
                p_bit = diff_bits[idx]
                w_prev = ws[idx]
                other_bits = [b for b in range(t) if b != p_bit]
                zeros = [m + b for b in other_bits if not ((w_prev >> b) & 1)]
                if zeros:
                    circuit.x(zeros)
                circuit.h(m + p_bit)
                circuit.append(
                    MCPhaseGate(math.pi, num_ctrl_qubits=t),
                    [j] + [m + b for b in other_bits] + [m + p_bit],
                )
                circuit.h(m + p_bit)
                if zeros:
                    circuit.x(zeros)

    iqft = QuantumCircuit(m)
    iqft.append(QFTGate(m).inverse(), range(m))
    iqft.append(PermutationGate(list(reversed(range(m)))), range(m))
    circuit.compose(to_qcore_basis(iqft), qubits=list(range(m)), inplace=True)

    decomp_probs = eval_marginal(circuit)
    for k in set(ref_probs) | set(decomp_probs):
        diff = abs(ref_probs.get(k, 0.0) - decomp_probs.get(k, 0.0))
        assert diff < 1e-10, (
            f"order_finding_7_15_m8[{k}]: ref={ref_probs.get(k, 0.0)} vs decomp={decomp_probs.get(k, 0.0)}"
        )

    # 3) Export in Q-Core's basis plus ctrl(k) @ p(λ), without gate definitions.
    allowed = set(QCORE_BASIS) | {"mcphase"}
    bad = {inst.operation.name for inst in circuit.data} - allowed
    assert not bad, f"unsupported gates in Shor circuit: {sorted(bad)}"
    text = qasm3.dumps(circuit, basis_gates=["mcphase"])
    assert "gate " not in text, text

    def ctrl(match):
        operands = match.group(2).split(", ")
        return f"ctrl({len(operands) - 1}) @ p({match.group(1)}) {match.group(2)};"

    text, count = re.subn(r"^mcphase\((.*)\) (.*);$", ctrl, text, flags=re.MULTILINE)
    assert count > 0 and "mcphase" not in text, text

    payload = {
        "generator": dict(
            GENERATOR,
            method=(
                "probabilities from qiskit.circuit.library.phase_estimation with a UnitaryGate "
                "permutation, the QASM is an independent Gray-code decomposition checked against it"
            ),
        ),
        "cases": [
            {
                "name": "order_finding_7_15_m8",
                "a": a,
                "n": n,
                "m": m,
                "num_target": t,
                "circuit_qasm": text,
                "probabilities": ref_probs,
            }
        ],
    }
    OUT_M17_SHOR.parent.mkdir(parents=True, exist_ok=True)
    OUT_M17_SHOR.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {len(payload['cases'])} Shor order-finding case to {OUT_M17_SHOR}")
# ---------------------------------------------------------------- M17: Simon's algorithm

OUT_M17_SIMON = FIXTURES / "m17_simon.json"

# (n, secret): every secret of n = 2, a spread up to n = 5 (lowest set bit varies)
M17_SIMON_CASES = [
    (2, 0b01), (2, 0b10), (2, 0b11),
    (3, 0b001), (3, 0b110), (3, 0b101), (3, 0b111),
    (4, 0b0001), (4, 0b1000), (4, 0b0110), (4, 0b1011), (4, 0b1111),
    (5, 0b00001), (5, 0b10000), (5, 0b10110), (5, 0b11011),
]


def _simon_circuit(n, secret):
    """Independent Qiskit build of the oracle f(x) = x xor x_j s (j = lowest set bit of s)."""
    j = (secret & -secret).bit_length() - 1
    qc = QuantumCircuit(2 * n)
    qc.h(range(n))
    for q in range(n):
        qc.cx(q, n + q)
    for i in range(n):
        if secret >> i & 1:
            qc.cx(j, n + i)
    qc.h(range(n))
    return qc


def write_m17_simon():
    import numpy as np

    cases = []
    for n, secret in M17_SIMON_CASES:
        qc = _simon_circuit(n, secret)
        _assert_in_basis(qc)
        probs = np.abs(np.asarray(statevector(qc))) ** 2
        # Marginal of the input register (qubits 0..n, little-endian index low bits).
        marginal = probs.reshape(1 << n, 1 << n).sum(axis=0)
        # Closed form: uniform on {y : y.s = 0 mod 2}.
        expected = np.array(
            [2.0 ** (1 - n) if bin(y & secret).count("1") % 2 == 0 else 0.0 for y in range(1 << n)]
        )
        assert np.max(np.abs(marginal - expected)) < 1e-12, (n, secret)
        cases.append(
            {
                "name": f"simon_n{n}_s{secret:0{n}b}",
                "n": n,
                "secret": secret,
                "probabilities": [float(p) for p in marginal],
            }
        )
    generator = dict(
        GENERATOR,
        method=(
            "AerSimulator(method='statevector'), transpile optimization_level=0; "
            "input-register marginal of an independently built Simon circuit, checked "
            "against the closed form (uniform on y.s = 0) within 1e-12"
        ),
    )
    OUT_M17_SIMON.write_text(json.dumps({"generator": generator, "cases": cases}, indent=1) + "\n")
    print(f"wrote {len(cases)} Simon cases to {OUT_M17_SIMON}")


if __name__ == "__main__":
    main()
