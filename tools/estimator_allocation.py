"""Shot allocation and term grouping for the shot-based estimator (#125).

Writes docs/benchmarks/estimator-allocation.md. Two parts:

- Analytic: for each Hamiltonian, state and grouping, the exact per-shot standard
  deviation sigma_g of every group (from Qiskit's Statevector) gives the estimator's
  variance at a total of N shots: sum_g sigma_g^2 / n_g. The table reports N * Var
  (independent of N) for the equal split (n_g = N / G), the coefficient-weighted split
  (n_g proportional to sum_k |c_k|) and the optimal split (n_g proportional to sigma_g,
  the limit a pilot round tries to reach). General commuting groups (Qiskit's
  `group_commuting(qubit_wise=False)`) are included for the record; Q-Core does not
  measure them.
- Empirical (needs the `qcore` module): `qcore.estimate` over many seeds at the same
  total shots, for each allocation and grouping it implements; the spread of the
  estimates across seeds is compared with the analytic value.

Run from the repository root:

    .venv-fixtures/bin/python -I tools/estimator_allocation.py --out docs/benchmarks/estimator-allocation.md
"""

import argparse
import math
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

# H2, STO-3G, Jordan-Wigner, 4 qubits, bond length 0.735 A (Qiskit Nature tutorial values).
H2 = [
    ("IIII", -0.8105479805373266),
    ("IIIZ", 0.1721839326191554),
    ("IIZI", -0.22575349222402372),
    ("IZII", 0.17218393261915543),
    ("ZIII", -0.2257534922240237),
    ("IIZZ", 0.12091263261776627),
    ("IZIZ", 0.16892753870087907),
    ("YYYY", 0.045232799946057826),
    ("XXYY", 0.045232799946057826),
    ("YYXX", 0.045232799946057826),
    ("XXXX", 0.045232799946057826),
    ("ZIIZ", 0.1661454325638241),
    ("IZZI", 0.1661454325638241),
    ("ZIZI", 0.17464343068300453),
    ("ZZII", 0.12091263261776627),
]


def label(n, letters):
    """Dense label with `letters` = {qubit: letter}; rightmost character is qubit 0."""
    return "".join(letters.get(q, "I") for q in reversed(range(n)))


def heisenberg(n, jxy=1.0, jz=0.5, h=0.3):
    """Open XXZ chain in a field, bond by bond: XX, YY, ZZ per bond, then Z per site."""
    terms = []
    for q in range(n - 1):
        terms.append((label(n, {q: "X", q + 1: "X"}), jxy))
        terms.append((label(n, {q: "Y", q + 1: "Y"}), jxy))
        terms.append((label(n, {q: "Z", q + 1: "Z"}), jz))
    terms += [(label(n, {q: "Z"}), h) for q in range(n)]
    return terms


def tfim(n, j=1.0, g=0.7):
    """Open transverse-field Ising chain: ZZ per bond, X per site."""
    return [(label(n, {q: "Z", q + 1: "Z"}), j) for q in range(n - 1)] + [
        (label(n, {q: "X"}), g) for q in range(n)
    ]


def random_paulis(n, count, seed):
    """`count` random 2- to 4-local terms, coefficients spread over two decades."""
    rng = np.random.default_rng(seed)
    terms, seen = [], set()
    while len(terms) < count:
        k = int(rng.integers(2, 5))
        qubits = rng.choice(n, size=k, replace=False)
        lab = label(n, {int(q): "XYZ"[int(rng.integers(3))] for q in qubits})
        if lab in seen:
            continue
        seen.add(lab)
        coeff = float(rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 0))
        terms.append((lab, coeff))
    return terms


def ansatz(n, layers, seed):
    """Hardware-efficient ansatz with fixed angles: ry, rz on every qubit, then a cx chain."""
    rng = np.random.default_rng(seed)
    c = QuantumCircuit(n)
    for _ in range(layers):
        for q in range(n):
            c.ry(float(rng.uniform(0, math.pi)), q)
            c.rz(float(rng.uniform(0, 2 * math.pi)), q)
        for q in range(n - 1):
            c.cx(q, q + 1)
    return c


# ---- groupings ------------------------------------------------------------------


def letters(lab):
    return {q: ch for q, ch in enumerate(reversed(lab)) if ch != "I"}


def qwc(a, b):
    la, lb = letters(a), letters(b)
    return all(la[q] == lb[q] for q in la.keys() & lb.keys())


def greedy(terms):
    """Q-Core's grouping: each term joins the first group it is qubit-wise compatible with."""
    groups = []  # (letters, members)
    for lab, c in terms:
        mine = letters(lab)
        for g in groups:
            if all(g[0][q] == ch for q, ch in mine.items() if q in g[0]):
                g[0].update(mine)
                g[1].append((lab, c))
                break
        else:
            groups.append((dict(mine), [(lab, c)]))
    return [m for _, m in groups]


def by_coefficient(terms):
    return greedy(sorted(terms, key=lambda t: -abs(t[1])))


def by_degree(terms):
    """Largest-degree-first colouring of the non-qubit-wise-commuting graph."""
    deg = [sum(not qwc(a, b) for b, _ in terms) for a, _ in terms]
    order = sorted(range(len(terms)), key=lambda i: -deg[i])
    return greedy([terms[i] for i in order])


def general(terms):
    op = SparsePauliOp.from_list(terms)
    return [list(zip(g.paulis.to_labels(), g.coeffs.real)) for g in op.group_commuting(qubit_wise=False)]


GROUPINGS = {
    "term order": greedy,
    "largest |c| first": by_coefficient,
    "largest degree first": by_degree,
    "general commuting": general,
}


# ---- analytic variances --------------------------------------------------------


def sigmas(groups, psi):
    out = []
    for g in groups:
        h = SparsePauliOp.from_list(g)
        mean = psi.expectation_value(h).real
        sq = psi.expectation_value((h @ h).simplify()).real
        out.append(math.sqrt(max(sq - mean * mean, 0.0)))
    return out


def shot_variances(groups, sig):
    """N * Var for the equal, weighted and optimal splits."""
    g = len(groups)
    w = [sum(abs(c) for _, c in grp) for grp in groups]
    equal = g * sum(s * s for s in sig)
    weighted = sum(w) * sum(s * s / wi for s, wi in zip(sig, w) if wi > 0)
    optimal = sum(sig) ** 2
    return equal, weighted, optimal


def non_identity(terms):
    return [(lab, c) for lab, c in terms if set(lab) != {"I"}]


def cases():
    n_h = 8
    return [
        ("H2 (4q, 15 terms)", H2, 4, ansatz(4, 2, 11)),
        (f"XXZ chain ({n_h}q, {len(heisenberg(n_h))} terms)", heisenberg(n_h), n_h, ansatz(n_h, 2, 12)),
        (f"TFIM chain ({n_h}q, {len(tfim(n_h))} terms)", tfim(n_h), n_h, ansatz(n_h, 2, 13)),
        ("random 2-4-local (6q, 40 terms)", random_paulis(6, 40, 14), 6, ansatz(6, 2, 15)),
    ]


def ground_state(terms, n):
    m = SparsePauliOp.from_list(terms).to_matrix()
    _, vecs = np.linalg.eigh(m)
    return Statevector(np.ascontiguousarray(vecs[:, 0]))


def analytic(out):
    out.append("## Analytic: N · Var at a fixed total of N shots\n")
    out.append(
        "Lower is better; the ratio column is weighted / equal. *G* is the number of "
        "measured groups. States: a fixed 2-layer hardware-efficient ansatz, and the exact "
        "ground state (what a VQE converges to).\n"
    )
    out.append("| Hamiltonian | state | grouping | G | equal | weighted | optimal | weighted/equal |")
    out.append("|---|---|---|---|---|---|---|---|")
    for name, terms, n, circ in cases():
        body = non_identity(terms)
        for sname, psi in [("ansatz", Statevector(circ)), ("ground", ground_state(terms, n))]:
            for gname, f in GROUPINGS.items():
                groups = f(body)
                eq, wt, opt = shot_variances(groups, sigmas(groups, psi))
                out.append(
                    f"| {name} | {sname} | {gname} | {len(groups)} | {eq:.4f} | {wt:.4f} | "
                    f"{opt:.4f} | {wt / eq:.2f} |"
                )
    out.append("")


def qcore_circuit(qc):
    import qcore

    c = qcore.Circuit(qc.num_qubits)
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name in ("ry", "rz"):
            getattr(c, name)(float(inst.operation.params[0]), qs[0])
        elif name == "cx":
            c.cx(qs[0], qs[1])
        else:
            raise ValueError(name)
    return c


def empirical(out, seeds, total):
    import qcore

    out.append(f"## Empirical: `qcore.estimate` over {seeds} seeds, {total} shots in total\n")
    out.append(
        "Ansatz states only. `spread` is the standard deviation of the estimates across "
        "seeds, `reported` the mean `std_error`, `analytic` the square root of the analytic "
        "variance (for `variance`, the optimal split's, which a pilot can only approach). "
        "`ratio` is spread² over the term-order equal split's spread², so the variance "
        "ratio at the same total. `bias` is `(mean − exact) / (spread / sqrt(seeds))`, "
        "`max |z|` the largest `|value − exact| / std_error` over the seeds. The equal split "
        f"runs `{total} // G` shots per group, the others take `shots={total}` as the "
        "total.\n"
    )
    out.append(
        "| Hamiltonian | grouping | allocation | G | spread | reported | analytic | "
        "ratio | bias | max \\|z\\| |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, terms, _, circ in cases():
        c = qcore_circuit(circ)
        psi = Statevector(circ)
        exact = psi.expectation_value(SparsePauliOp.from_list(terms)).real
        body = non_identity(terms)
        equal_spread = None
        for grouping, f in [("term_order", greedy), ("largest_first", by_coefficient)]:
            groups = f(body)
            g = len(groups)
            eq, wt, opt = shot_variances(groups, sigmas(groups, psi))
            for alloc, nvar in [("equal", eq), ("weighted", wt), ("variance", opt)]:
                shots = total // g if alloc == "equal" else total
                used = shots * g if alloc == "equal" else total
                vals, errs = [], []
                for s in range(seeds):
                    e = qcore.estimate(c, terms, shots, seed=s, allocation=alloc, grouping=grouping)
                    assert e["groups"] == g, (name, grouping, e["groups"], g)
                    assert sum(e["group_shots"]) == used
                    vals.append(e["value"])
                    errs.append(e["std_error"])
                vals, errs = np.array(vals), np.array(errs)
                spread = float(vals.std(ddof=1))
                if equal_spread is None:
                    equal_spread = spread
                bias = (float(vals.mean()) - exact) / (spread / math.sqrt(seeds))
                z = float(np.max(np.abs(vals - exact) / errs))
                out.append(
                    f"| {name} | {grouping} | {alloc} | {g} | {spread:.5f} | "
                    f"{float(errs.mean()):.5f} | {math.sqrt(nvar / used):.5f} | "
                    f"{(spread / equal_spread) ** 2:.2f} | {bias:+.2f} | {z:.2f} |"
                )
    out.append("")


FINDINGS = """## Findings

- **`allocation="variance"` (pilot round) lowers the variance at the same total on
  every benchmark**, by 0.39× (H2), 0.92× (XXZ chain), 0.64× (random 2-4-local) and
  0.36× with `largest_first`; on the transverse-field Ising chain the equal split is
  already within 1.4 % of optimal (analytic) and the pilot ties it (0.99×). Its
  spread matches the analytic optimum within a few per cent: the pilot (a tenth of
  the shots) and its pseudo-shot cost little.
- **`allocation="weighted"` (`Σ |c|`)** needs no pilot and does as well on the
  ansatz states (0.61×, 0.97×, 0.62×, 0.36×), but it is only a bound on each group's
  spread: at the H2 ground state, where the big diagonal group barely fluctuates, it
  is 1.85× *worse* than the equal split (analytic table), and 1.04× on the Ising
  chain. It is the cheaper option far from an eigenstate, not the default advice.
- **Pilot without a prior fails:** with plain pilot sample deviations, a group whose
  ten pilot shots happened to agree got no further shots. On a 3-group test that
  happens to about 6 % of seeds (`0.75^10`), and there the estimate was 10 standard
  deviations off while reporting an error of 0.005. One pseudo-shot at the bound
  `(Σ |c|)²` fixes it; it is in `Allocation::Variance`.
- **Grouping by decreasing `|c|` (`largest_first`)** changes nothing on the
  structured Hamiltonians (same groups) and helps the unstructured one: 12 groups
  instead of 14, analytic variance 0.75× of term order under the equal split and
  0.54× under the weighted one.
  Largest-degree-first colouring gives fewer groups (11) but a larger variance, since
  the variance depends on which terms share a group, not on the group count.
- **General commuting groups** are not implemented. Analytically they pay off only
  for H2 under the equal split (2 groups instead of 5, 0.42×); once shots are
  allocated by variance the qubit-wise groups come within 1.2× (ansatz) or equal
  them (ground state), and on the XXZ chain at its ground state and on the random
  Hamiltonian general groups are worse than qubit-wise ones with `largest_first`.
  They would also need a Clifford diagonalisation circuit per group (more two-qubit
  gates, so more error under noise). Recorded as a design decision in `docs/DESIGN.md`.
- **Defaults are unchanged:** `allocation="equal"` and `grouping="term_order"` give
  exactly the 0.6.0 estimates per seed (pinned in the Rust tests). Every estimate in
  the tables stays within 5σ of the exact value (largest `|z|` 4.19 over 48 000
  runs) and the mean over 2000 seeds within 2.1 standard errors of it.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--seeds", type=int, default=2000)
    p.add_argument("--shots", type=int, default=6000)
    p.add_argument("--analytic-only", action="store_true")
    a = p.parse_args()
    out = [
        "# Estimator: shot allocation and term grouping\n",
        "Issue #125. Generated by `tools/estimator_allocation.py` (seeded, so it reproduces "
        "these numbers); see its docstring for the method.\n",
        FINDINGS,
    ]
    analytic(out)
    if not a.analytic_only:
        empirical(out, a.seeds, a.shots)
    text = "\n".join(out) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
