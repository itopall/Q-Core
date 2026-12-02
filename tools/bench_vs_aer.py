"""Wall-clock state-vector timings: Q-Core (Python bindings) vs Qiskit Aer.

Circuits are built in Qiskit, transpiled to Q-Core's gate set, exported with
qiskit.qasm3.dumps and parsed by qcore.from_qasm3, so both simulators run the
same gate list. Results are a baseline for future work, not a performance claim.

What is timed (median of --repeats runs after one warm-up run):
- qcore parse : qcore.from_qasm3(text)
- qcore sim   : qcore.expectation(circuit, [("I"*n, 1.0)], fuse=…, parallel=…) —
                final state plus one O(2^n) pass, without converting 2^n amplitudes
                to Python objects; seven settings, each adding one step:
                  plain      fuse=False,                       simd=False, parallel=False, block_qubits=0
                  +1q fusion fuse=True, fuse_two_qubit=False,  simd=False, parallel=False, block_qubits=0
                  +2q fusion fuse=True, fuse_two_qubit=True,   simd=False, parallel=False, block_qubits=0
                  +simd      fuse=True, fuse_two_qubit=True,   simd=True,  parallel=False, block_qubits=0
                  +parallel  as +simd with parallel=True,                                  block_qubits=0
                  +blocking  all on except remap=False
                  +remap     all on (the defaults)
- aer 1 thread / aer default : AerSimulator(method="statevector").run(...).result()
                on a pre-transpiled circuit with save_expectation_value(I…I),
                so neither side transfers 2^n amplitudes to Python

Before timing, states are compared (up to global phase) for n <= 16.

Usage (after `maturin develop --release`, see README.md):
    .venv-fixtures/bin/python -I tools/bench_vs_aer.py --out docs/benchmarks/m3-statevector.md
"""

import argparse
import os
import pathlib
import platform
import statistics
import subprocess
import time

import numpy as np
import qcore
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit, qasm3, transpile
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator

QCORE_BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
               "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]
REPO = pathlib.Path(__file__).resolve().parent.parent


def qft_circuit(n):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(0.1 + 0.05 * q, q)
    qc.append(QFTGate(n), range(n))
    return qc


def random_layers(n):
    return random_circuit(n, 20, max_operands=2, seed=1000 + n)


FAMILIES = {"qft": qft_circuit, "random-d20": random_layers}


def median_time(fn, repeats):
    fn()  # warm-up
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def aer_runner(qc, threads):
    """Aer returns ⟨I…I⟩ like the Q-Core timing, so neither side ships 2^n amplitudes."""
    sim = AerSimulator(method="statevector", max_parallel_threads=threads)
    ref = transpile(qc, sim, optimization_level=0)
    ref.save_expectation_value(Pauli("I" * qc.num_qubits), list(range(qc.num_qubits)))
    return lambda: sim.run(ref).result()


def check_states(n, circuit, qc):
    ours = np.array(qcore.statevector(circuit))
    sim = AerSimulator(method="statevector")
    ref = qc.copy()
    ref.save_statevector()
    theirs = np.asarray(sim.run(ref).result().get_statevector())
    i = int(np.argmax(np.abs(theirs)))
    phase = ours[i] / theirs[i]
    phase /= abs(phase)
    deviation = float(np.max(np.abs(ours - phase * theirs)))
    if deviation > 1e-9:
        raise SystemExit(f"state mismatch at n={n}: {deviation:e}")


def machine():
    cpu = platform.processor() or "unknown CPU"
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        git = ["git", "-C", str(REPO)]
        commit = subprocess.run(git + ["rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--", "crates", "bindings"],
                               capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            commit += " + uncommitted changes"
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "CPU": f"{cpu} ({os.cpu_count()} logical cores)",
        "OS": f"{platform.system()} {platform.release()}",
        "Python": platform.python_version(),
        "Qiskit / Aer": f"{qiskit.__version__} / {qiskit_aer.__version__}",
        "Q-Core commit": commit,
    }


def main():
    parser = argparse.ArgumentParser(description="State-vector timings: Q-Core vs Qiskit Aer.")
    parser.add_argument("--sizes", default="10,14,18,20,22")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]

    header = ("| circuit | n | ops | qcore parse (ms) | qcore plain (ms) | qcore +1q fusion (ms) "
              "| qcore +2q fusion (ms) | qcore +simd (ms) | qcore +parallel (ms) | qcore +blocking (ms) "
              "| qcore +remap (ms) | aer 1 thread (ms) | aer default (ms) | +simd / aer-1t "
              "| +remap / aer default |")
    rows = [header, "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for family, build in FAMILIES.items():
        for n in sizes:
            qc = transpile(build(n), basis_gates=QCORE_BASIS, optimization_level=0)
            text = qasm3.dumps(qc)
            circuit = qcore.from_qasm3(text)
            if n <= 16:
                check_states(n, circuit, qc)
            identity = [("I" * n, 1.0)]
            t_parse = median_time(lambda: qcore.from_qasm3(text), args.repeats)
            def qcore_time(**switches):
                return median_time(
                    lambda: qcore.expectation(circuit, identity, **switches), args.repeats)

            off = {"block_qubits": 0}
            t_plain = qcore_time(fuse=False, simd=False, parallel=False, **off)
            t_fuse1 = qcore_time(fuse=True, fuse_two_qubit=False, simd=False, parallel=False, **off)
            t_fuse2 = qcore_time(fuse=True, fuse_two_qubit=True, simd=False, parallel=False, **off)
            t_simd = qcore_time(fuse=True, fuse_two_qubit=True, simd=True, parallel=False, **off)
            t_par = qcore_time(**off)
            t_block = qcore_time(remap=False)
            t_remap = qcore_time()
            t_aer1 = median_time(aer_runner(qc, 1), args.repeats)
            t_aer = median_time(aer_runner(qc, 0), args.repeats)
            row = (f"| {family} | {n} | {len(circuit)} | {t_parse * 1e3:.2f} | {t_plain * 1e3:.1f} "
                   f"| {t_fuse1 * 1e3:.1f} | {t_fuse2 * 1e3:.1f} | {t_simd * 1e3:.1f} "
                   f"| {t_par * 1e3:.1f} | {t_block * 1e3:.1f} | {t_remap * 1e3:.1f} "
                   f"| {t_aer1 * 1e3:.1f} | {t_aer * 1e3:.1f} "
                   f"| {t_simd / t_aer1:.2f}× | {t_remap / t_aer:.2f}× |")
            rows.append(row)
            print(row, flush=True)

    info = "\n".join(f"- {k}: {v}" for k, v in machine().items())
    report = (
        "# State-vector benchmark: Q-Core vs Qiskit Aer\n\n"
        "Generated by `tools/bench_vs_aer.py`; see its docstring for exactly what is timed.\n"
        "Q-Core columns: `plain` = optimised kernels only, single-threaded; `+1q fusion` adds\n"
        "single-qubit gate fusion; `+2q fusion` adds two-qubit block fusion; `+simd` adds\n"
        "the AVX2 loops (all single-threaded so far); `+parallel` adds rayon kernels;\n"
        "`+blocking` adds cache blocking; `+remap` adds qubit remapping (the default settings).\n"
        "Aer is a tuned simulator. These are measurements, not a performance claim.\n"
        "At small n, Aer's times are dominated by per-job overhead (Python, result objects),\n"
        "so ratios there say little about simulation speed.\n\n"
        f"{info}\n- Q-Core build: `maturin develop --release`\n"
        f"- Median of {args.repeats} runs after one warm-up\n\n" + "\n".join(rows) + "\n"
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
