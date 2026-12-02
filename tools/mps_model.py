"""Matrix-product-state (MPS) prototype and cost model for a Q-Core MPS backend.

Written to decide whether and how to build an MPS backend (issue #44, milestone M7);
results and recommendation in docs/benchmarks/mps-backend-model.md.

The prototype is a plain NumPy MPS with the semantics proposed for Q-Core:
- one site tensor A[k] of shape (chi_left, 2, chi_right) per physical position k, and a
  logical -> physical layout (qubit q sits at position layout[q]);
- a mixed canonical form with one orthogonality centre; a two-qubit gate on
  neighbouring positions moves the centre there (QR sweeps), contracts the pair into
  theta, applies the 4x4 gate and splits theta with an SVD;
- truncation as in Aer: drop the smallest singular values whose squares sum to at most
  `threshold` (relative to the pair's norm), then cap at `max_bond`, renormalise and add
  the dropped weight to `discarded`;
- a gate on non-neighbouring qubits first moves one qubit next to the other with
  adjacent swaps and either keeps the new layout ("keep", like qubit remapping in the
  state vector) or swaps it back ("back"); "keep" restores the identity layout at the end;
- sampling is sequential: with the centre at position 0, each site's conditional
  probabilities follow from a chi-vector, so a shot costs O(n chi^2) and needs no
  re-simulation.

It also contains the one-sided Jacobi SVD proposed for the Rust code, to measure its
sweep count and accuracy against LAPACK.

Checks run first (--check, also part of every run):
- exact agreement with qiskit's Statevector for small n without truncation (1e-12);
- sequential-sampling conditionals multiply to |amplitude|^2 for every bitstring;
- a deliberate mutation of the gate contraction (wrong index order) must fail the
  statevector check;
- the Jacobi SVD matches LAPACK singular values to 1e-12 relative.

    .venv-fixtures/bin/python -I tools/mps_model.py --check
    .venv-fixtures/bin/python -I tools/mps_model.py --profiles   # bond dimension vs n
    .venv-fixtures/bin/python -I tools/mps_model.py --timings    # Aer MPS vs Aer statevector
    .venv-fixtures/bin/python -I tools/mps_model.py --jacobi     # Jacobi SVD sweeps and cost
"""
import argparse
import statistics
import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Operator, Pauli, Statevector
from qiskit_aer import AerSimulator

BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
         "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


# --------------------------------------------------------------------------- circuits

def qft(n):
    """The benchmark QFT of tools/bench_vs_aer.py: a product state, then QFT with swaps."""
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(0.1 + 0.05 * q, q)
    qc.append(QFTGate(n), range(n))
    return qc


def random_d20(n):
    """The benchmark random circuit of tools/bench_vs_aer.py (all-to-all two-qubit gates)."""
    return random_circuit(n, 20, max_operands=2, seed=1000 + n)


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qc


def brickwork(depth):
    """Nearest-neighbour layers of random ry/rz and cz; entanglement grows with depth."""
    def build(n):
        rng = np.random.default_rng(7 + n)
        qc = QuantumCircuit(n)
        for layer in range(depth):
            for q in range(n):
                qc.ry(rng.uniform(0, np.pi), q)
                qc.rz(rng.uniform(0, np.pi), q)
            for q in range(layer % 2, n - 1, 2):
                qc.cz(q, q + 1)
        return qc
    return build


def ising_trotter(steps, dt=0.1, j=1.0, h=1.0):
    """First-order Trotter steps of a transverse-field Ising chain from |0...0>."""
    def build(n):
        qc = QuantumCircuit(n)
        for _ in range(steps):
            for q in range(n - 1):
                qc.rzz(2 * j * dt, q, q + 1)
            for q in range(n):
                qc.rx(2 * h * dt, q)
        return qc
    return build


def qaoa_ring(p=1):
    def build(n):
        rng = np.random.default_rng(11 + n)
        qc = QuantumCircuit(n)
        qc.h(range(n))
        for _ in range(p):
            gamma, beta = rng.uniform(0, np.pi, 2)
            for q in range(n):
                qc.rzz(gamma, q, (q + 1) % n)
            qc.rx(2 * beta, range(n))
        return qc
    return build


FAMILIES = {
    "qft": qft,
    "random-d20": random_d20,
    "ghz": ghz,
    "brickwork-d4": brickwork(4),
    "brickwork-d8": brickwork(8),
    "ising-10": ising_trotter(10),
    "qaoa-ring-p1": qaoa_ring(1),
}


def lowered(qc):
    return transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=0)


# --------------------------------------------------------------------------- MPS

class Mps:
    def __init__(self, n, threshold=1e-16, max_bond=None, routing="back", mutate=False):
        self.n = n
        self.sites = [np.zeros((1, 2, 1), dtype=complex) for _ in range(n)]
        for a in self.sites:
            a[0, 0, 0] = 1.0
        self.layout = list(range(n))     # logical qubit -> position
        self.at = list(range(n))         # position -> logical qubit
        self.centre = 0
        self.threshold = threshold
        self.max_bond = max_bond
        self.routing = routing
        self.mutate = mutate
        self.discarded = 0.0
        self.svds = 0
        self.swaps = 0
        self.flops = 0.0                 # complex multiply-adds of contractions + SVD model
        self.max_chi = 1
        self.global_phase = 0.0

    # -- canonical form
    def move_centre(self, k):
        while self.centre < k:
            c = self.centre
            a = self.sites[c]
            l, d, r = a.shape
            q, rr = np.linalg.qr(a.reshape(l * d, r))
            self.sites[c] = q.reshape(l, d, -1)
            self.sites[c + 1] = np.einsum("ab,bdr->adr", rr, self.sites[c + 1])
            self.centre += 1
        while self.centre > k:
            c = self.centre
            a = self.sites[c]
            l, d, r = a.shape
            q, rr = np.linalg.qr(a.reshape(l, d * r).T)
            self.sites[c] = q.T.reshape(-1, d, r)
            self.sites[c - 1] = np.einsum("ldb,ab->lda", self.sites[c - 1], rr)
            self.centre -= 1

    # -- gates
    def apply_1q(self, u, q):
        k = self.layout[q]
        self.sites[k] = np.einsum("st,ltr->lsr", u, self.sites[k])

    def apply_pair(self, u, k, first_left):
        """Apply 4x4 `u` (Qiskit order: index = b_first + 2 b_second) on positions k, k+1."""
        self.move_centre(k)
        a, b = self.sites[k], self.sites[k + 1]
        l, r = a.shape[0], b.shape[2]
        theta = np.einsum("lam,mbr->labr", a, b)
        g = u.reshape(2, 2, 2, 2)  # (second_out, first_out, second_in, first_in)
        if first_left != self.mutate:
            theta = np.einsum("BAba,labr->lABr", g, theta)
        else:
            theta = np.einsum("BAba,lbar->lBAr", g, theta)
        m = theta.reshape(l * 2, 2 * r)
        uu, s, vh = np.linalg.svd(m, full_matrices=False)
        self.svds += 1
        rows, cols = m.shape
        self.flops += l * a.shape[2] * 4 * r + 16 * l * r + svd_cost(rows, cols)
        weight = float(np.sum(s ** 2))
        keep = len(s)
        tail = 0.0
        while keep > 1 and tail + s[keep - 1] ** 2 <= self.threshold * weight:
            tail += s[keep - 1] ** 2
            keep -= 1
        if self.max_bond is not None and keep > self.max_bond:
            keep = self.max_bond
        dropped = float(np.sum(s[keep:] ** 2)) / weight
        self.discarded += dropped
        s = s[:keep] / np.sqrt(np.sum(s[:keep] ** 2) / weight)
        self.sites[k] = uu[:, :keep].reshape(l, 2, keep)
        self.sites[k + 1] = (s[:, None] * vh[:keep]).reshape(keep, 2, r)
        self.centre = k + 1
        self.max_chi = max(self.max_chi, keep)

    def swap_positions(self, k):
        self.apply_pair(SWAP, k, True)
        self.swaps += 1
        qa, qb = self.at[k], self.at[k + 1]
        self.at[k], self.at[k + 1] = qb, qa
        self.layout[qa], self.layout[qb] = k + 1, k

    def apply_2q(self, u, qa, qb):
        moved = []
        while abs(self.layout[qa] - self.layout[qb]) > 1:
            # move qb one step towards qa
            kb = self.layout[qb]
            k = kb - 1 if kb > self.layout[qa] else kb
            self.swap_positions(k)
            moved.append(k)
        k = min(self.layout[qa], self.layout[qb])
        self.apply_pair(u, k, self.layout[qa] == k)
        if self.routing == "back":
            for k in reversed(moved):
                self.swap_positions(k)

    def restore_layout(self):
        for i in range(self.n):  # bubble sort by adjacent swaps
            for k in range(self.n - 1 - i):
                if self.at[k] > self.at[k + 1]:
                    self.swap_positions(k)

    def run(self, qc):
        self.global_phase += float(qc.global_phase)
        for inst in qc.data:
            qs = [qc.find_bit(q).index for q in inst.qubits]
            name = inst.operation.name
            if name in ("barrier",):
                continue
            u = Operator(inst.operation).data
            if len(qs) == 1:
                self.apply_1q(u, qs[0])
            elif len(qs) == 2:
                self.apply_2q(u, qs[0], qs[1])
            else:
                raise ValueError(f"{name} on {len(qs)} qubits")
        self.restore_layout()
        return self

    # -- readout
    def memory_bytes(self):
        return sum(a.size for a in self.sites) * 16

    def bonds(self):
        return [a.shape[2] for a in self.sites[:-1]]

    def statevector(self):
        psi = self.sites[0]
        for a in self.sites[1:]:
            psi = np.einsum("...m,mdr->...dr", psi, a)
        psi = psi.reshape((2,) * self.n)  # axis k = position k = qubit k after restore
        psi = psi.transpose(list(reversed(range(self.n)))).reshape(-1)
        return np.exp(1j * self.global_phase) * psi

    def conditional_probabilities(self, bits):
        """Product of sequential conditionals for one bitstring (qubit k = bits[k])."""
        self.move_centre(0)
        v = np.ones(1, dtype=complex)
        prob = 1.0
        for k, a in enumerate(self.sites):
            branch = [np.einsum("l,ldr->dr", v, a)[s] for s in (0, 1)]
            p = np.array([np.vdot(x, x).real for x in branch])
            p /= p.sum()
            prob *= p[bits[k]]
            v = branch[bits[k]] / np.linalg.norm(branch[bits[k]])
        return prob

    def sample(self, shots, rng):
        self.move_centre(0)
        out = []
        for _ in range(shots):
            v = np.ones(1, dtype=complex)
            bits = []
            for a in self.sites:
                branch = np.einsum("l,ldr->dr", v, a)
                p0 = np.vdot(branch[0], branch[0]).real
                p1 = np.vdot(branch[1], branch[1]).real
                s = int(rng.random() * (p0 + p1) >= p0)
                bits.append(s)
                v = branch[s] / np.linalg.norm(branch[s])
            out.append(bits)
        return out


def svd_cost(m, n):
    """Model: one-sided Jacobi on the narrower side, ~3.5 m n^2 complex MACs per sweep."""
    m, n = max(m, n), min(m, n)
    return JACOBI_SWEEPS * 3.5 * m * n * n


JACOBI_SWEEPS = 10  # measured: 8-14 sweeps at tol 1e-15 (--jacobi)


# --------------------------------------------------------------------------- Jacobi SVD

def jacobi_svd(a, tol=1e-15, max_sweeps=60):
    """One-sided (Hestenes) Jacobi SVD, as proposed for Rust: returns s (descending), sweeps."""
    u = np.array(a, dtype=complex)
    if u.shape[0] < u.shape[1]:
        u = u.conj().T
    n = u.shape[1]
    for sweep in range(1, max_sweeps + 1):
        rotated = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                alpha = np.vdot(u[:, i], u[:, i]).real
                beta = np.vdot(u[:, j], u[:, j]).real
                gamma = np.vdot(u[:, i], u[:, j])
                if abs(gamma) <= tol * np.sqrt(alpha * beta) or abs(gamma) == 0:
                    continue
                rotated = True
                phase = gamma / abs(gamma)
                zeta = (beta - alpha) / (2 * abs(gamma))
                t = np.sign(zeta) / (abs(zeta) + np.sqrt(1 + zeta * zeta)) if zeta != 0 else 1.0
                c = 1 / np.sqrt(1 + t * t)
                s = c * t
                ui = u[:, i].copy()
                u[:, i] = c * ui - s * np.conj(phase) * u[:, j]
                u[:, j] = s * phase * ui + c * u[:, j]
        if not rotated:
            return np.sort(np.linalg.norm(u, axis=0))[::-1], sweep
    raise RuntimeError("Jacobi SVD did not converge")


# --------------------------------------------------------------------------- checks

def reference_state(qc):
    return Statevector(qc).data


def check():
    rng = np.random.default_rng(1)
    worst = 0.0
    for name in ("qft", "random-d20", "brickwork-d4", "ising-10", "qaoa-ring-p1"):
        for n in (2, 3, 5, 8):
            qc = lowered(FAMILIES[name](n))
            for routing in ("keep", "back"):
                mps = Mps(n, threshold=0.0, routing=routing).run(qc)
                dev = float(np.max(np.abs(mps.statevector() - reference_state(qc))))
                worst = max(worst, dev)
                assert dev < 1e-12, (name, n, routing, dev)
    print(f"statevector agreement: worst deviation {worst:.1e} (limit 1e-12)")

    qc = lowered(FAMILIES["random-d20"](8))
    mps = Mps(8, threshold=0.0).run(qc)
    probs = np.abs(reference_state(qc)) ** 2
    dev = 0.0
    for idx in range(2 ** 8):
        bits = [(idx >> k) & 1 for k in range(8)]
        dev = max(dev, abs(mps.conditional_probabilities(bits) - probs[idx]))
    assert dev < 1e-12, dev
    shots = mps.sample(20000, rng)
    counts = np.zeros(2 ** 8)
    for bits in shots:
        counts[sum(b << k for k, b in enumerate(bits))] += 1
    expected = probs * len(shots)
    bins = expected >= 5
    chi2 = float(np.sum((counts[bins] - expected[bins]) ** 2 / expected[bins]))
    dof = int(bins.sum()) - 1
    limit = dof + 5 * np.sqrt(2 * dof)
    print(f"sequential sampling: conditionals vs |amp|^2 {dev:.1e}; "
          f"20000 shots chi^2 {chi2:.0f} for {dof} dof (limit {limit:.0f})")
    assert chi2 < limit, chi2

    caught = False
    try:
        mps = Mps(5, threshold=0.0, mutate=True).run(lowered(FAMILIES["random-d20"](5)))
        dev = np.max(np.abs(mps.statevector() - reference_state(lowered(FAMILIES["random-d20"](5)))))
        caught = dev > 1e-6
    except AssertionError:
        caught = True
    assert caught, "mutation of the gate contraction was not detected"
    print("mutation (swapped gate index order) detected by the statevector check")

    for shape in ((8, 8), (32, 16), (64, 64)):
        a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        s, _ = jacobi_svd(a)
        ref = np.linalg.svd(a, compute_uv=False)
        rel = float(np.max(np.abs(s - ref) / ref[0]))
        assert rel < 1e-12, (shape, rel)
    print("Jacobi SVD matches LAPACK singular values (relative 1e-12)")


# --------------------------------------------------------------------------- reports

def profiles(args):
    rows = []
    exact, loose = (1e-16,), (1e-16, 1e-10)
    plan = [
        ("qft", [8, 12, 16], loose),
        ("qft", [20, 24, 32], (1e-10,)),
        ("random-d20", [8, 10, 12, 14], exact),
        ("ghz", [16, 64, 256], exact),
        ("brickwork-d4", [16, 32, 64, 128], exact),
        ("brickwork-d8", [16, 32, 64, 128], loose),
        ("ising-10", [16, 32, 64, 128], loose),
        ("qaoa-ring-p1", [16, 32, 64, 128], exact),
    ]
    print("| circuit | n | threshold | max chi | mean bond | MPS memory | state vector memory "
          "| discarded weight | 2q gates | swaps | model MACs | prototype s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, ns, thresholds in plan:
        for n in ns:
            qc = lowered(FAMILIES[name](n))
            twoq = sum(1 for i in qc.data if len(i.qubits) == 2)
            for threshold in thresholds:
                t0 = time.perf_counter()
                mps = Mps(n, threshold=threshold).run(qc)
                dt = time.perf_counter() - t0
                b = mps.bonds()
                print(f"| {name} | {n} | {threshold:.0e} | {mps.max_chi} | {statistics.mean(b):.1f} "
                      f"| {fmt_bytes(mps.memory_bytes())} | {fmt_bytes(16 * 2 ** n)} "
                      f"| {mps.discarded:.1e} | {twoq} | {mps.swaps} | {mps.flops:.2e} | {dt:.2f} |",
                      flush=True)
    print()
    print("routing: keep the moved layout ('keep') vs swap back after each gate ('back')")
    print("| circuit | n | swaps keep | swaps back | max chi keep | max chi back |")
    print("|---|---|---|---|---|---|")
    for name, n in (("qft", 12), ("qft", 16), ("random-d20", 12), ("qaoa-ring-p1", 32)):
        qc = lowered(FAMILIES[name](n))
        k = Mps(n, routing="keep").run(qc)
        bk = Mps(n, routing="back").run(qc)
        print(f"| {name} | {n} | {k.swaps} | {bk.swaps} | {k.max_chi} | {bk.max_chi} |", flush=True)


def fmt_bytes(x):
    if x >= 2 ** 60:
        return f"2^{int(x).bit_length() - 1} B"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if x < 1024:
            return f"{x:.0f} {unit}"
        x /= 1024
    return f"{x:.0f} PiB"


def median_time(fn, repeats=3):
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def aer_time(qc, method, threads):
    sim = AerSimulator(method=method, max_parallel_threads=threads)
    ref = qc.copy()  # already in Q-Core's basis, which Aer runs natively; no 63-qubit target
    ref.save_expectation_value(Pauli("I" * qc.num_qubits), list(range(qc.num_qubits)))
    return median_time(lambda: sim.run(ref).result())


def timings(args):
    """Both simulators on one thread: the MPS proposal is sequential per gate, and the
    shared machine made all-core state-vector timings too noisy to compare."""
    plan = {
        "qft": [12, 16, 20, 24],
        "random-d20": [12, 16],
        "brickwork-d8": [16, 20, 24, 26, 64, 128],
        "ising-10": [16, 20, 24, 26, 64, 128],
        "qaoa-ring-p1": [16, 20, 24, 26, 64, 128],
        "ghz": [24, 26, 1000],
    }
    print("| circuit | n | aer statevector (ms) | aer MPS (ms) | MPS / SV |")
    print("|---|---|---|---|---|")
    for name, ns in plan.items():
        if args.only and name not in args.only:
            continue
        for n in ns:
            qc = lowered(FAMILIES[name](n))
            sv = aer_time(qc, "statevector", 1) * 1e3 if n <= 26 else None
            mps = aer_time(qc, "matrix_product_state", 1) * 1e3
            ratio = f"{mps / sv:.2f}×" if sv else "—"
            sv_s = f"{sv:.1f}" if sv else f"— ({fmt_bytes(16 * 2 ** n)})"
            print(f"| {name} | {n} | {sv_s} | {mps:.1f} | {ratio} |", flush=True)


def jacobi(args):
    rng = np.random.default_rng(3)
    print("| matrix | sweeps (mean of 5) | max relative error vs LAPACK |")
    print("|---|---|---|")
    for shape in ((16, 16), (32, 32), (64, 64), (128, 64), (128, 128)):
        sweeps, err = [], 0.0
        for _ in range(5):
            a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            s, k = jacobi_svd(a)
            ref = np.linalg.svd(a, compute_uv=False)
            err = max(err, float(np.max(np.abs(s - ref) / ref[0])))
            sweeps.append(k)
        print(f"| {shape[0]}×{shape[1]} random complex | {statistics.mean(sweeps):.1f} | {err:.1e} |")
    # Theta matrices from a real run: entangled but structured
    qc = lowered(FAMILIES["brickwork-d8"](24))
    mps = Mps(24)
    captured = []
    orig = np.linalg.svd

    def spy(m, full_matrices=False, **kw):
        if min(m.shape) >= 16 and len(captured) < 5:
            captured.append(m.copy())
        return orig(m, full_matrices=full_matrices, **kw)
    np.linalg.svd = spy
    try:
        mps.run(qc)
    finally:
        np.linalg.svd = orig
    for m in captured:
        s, k = jacobi_svd(m)
        ref = orig(m, compute_uv=False)
        err = float(np.max(np.abs(s - ref) / ref[0]))
        print(f"| {m.shape[0]}×{m.shape[1]} theta from brickwork-d8 n=24 | {k} | {err:.1e} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--profiles", action="store_true")
    ap.add_argument("--timings", action="store_true")
    ap.add_argument("--jacobi", action="store_true")
    ap.add_argument("--only", nargs="*", help="--timings: only these circuit families")
    args = ap.parse_args()
    check()
    if args.profiles:
        profiles(args)
    if args.timings:
        timings(args)
    if args.jacobi:
        jacobi(args)


if __name__ == "__main__":
    main()
