"""Cost model of Q-Core's gate fusion: the current two-qubit rules vs a three-qubit extension.

Written to decide whether three-qubit block fusion is worth implementing (issue #17);
results and conclusion in docs/benchmarks/three-qubit-fusion-model.md.

Each kernel application is costed as
  memory: share of the state read and written (full pass = 1, cx/swap = 0.5, cz/cp = 0.25)
  arith:  complex multiplies per amplitude (2x2 = 2, diagonal = 1, 4x4 = 4, 8x8 = 8).
These are rough weights, not timings: diagonal blocks are costed as dense, and the
three-qubit model picks the cheaper of dense-8x8 or a two-qubit replay per block,
so it is an optimistic upper bound for three-qubit fusion.

With --blocking it instead models cache blocking (issue #19; results in
docs/benchmarks/cache-blocking-model.md): the state is split into chunks of 2^c
amplitudes, and a run of kernels that only touch qubits below c costs one pass over
the state instead of one per kernel. Arithmetic does not change.

With --remap it models qubit remapping on top of in-order blocking (issue #23; results
in docs/benchmarks/qubit-remapping-model.md): a logical -> physical qubit map lets a
permutation pass move the qubits of the next stretch of kernels below c, so the whole
stretch runs chunk-wise. Permutations are pure data movement and are costed as passes.

With --permutation it turns pass counts into time (issue #27; results in
docs/benchmarks/batched-permutation-model.md): two constants fitted on measured runs
without and with blocking, checked against the measured swap variant, then used to
predict an in-place batched permutation pass and an out-of-place gather.

    .venv-fixtures/bin/python -I tools/fusion_model.py              # three-qubit fusion
    .venv-fixtures/bin/python -I tools/fusion_model.py --blocking   # cache blocking
    .venv-fixtures/bin/python -I tools/fusion_model.py --remap      # qubit remapping
    .venv-fixtures/bin/python -I tools/fusion_model.py --permutation  # batched permutation
"""
import argparse
import sys

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit

BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
         "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]
DIAG_1Q = {"z", "s", "sdg", "t", "tdg", "rz", "p", "id"}

# (memory, arith)
COST = {
    "1q": (1.0, 2.0), "1q_diag": (1.0, 1.0), "x": (1.0, 0.0),
    "cx": (0.5, 0.0), "swap": (0.5, 0.0), "cz": (0.25, 0.0), "cp": (0.25, 0.25),
    "dense4": (1.0, 4.0), "dense8": (1.0, 8.0),
}


def ops_of(qc):
    out = []
    for inst in qc.data:
        qs = tuple(qc.find_bit(q).index for q in inst.qubits)
        out.append((inst.operation.name, qs))
    return out


class Cost:
    def __init__(self):
        self.mem = 0.0
        self.arith = 0.0
        self.kernels = 0
        # Kernel sequence as emitted: (kind, qubits, memory, arith).
        self.log = []

    def add(self, kind, qubits=()):
        m, a = COST[kind]
        self.mem += m
        self.arith += a
        self.kernels += 1
        self.log.append((kind, tuple(qubits), m, a))


def single_kind(names):
    if names == ["x"]:
        return "x"
    return "1q_diag" if all(n in DIAG_1Q for n in names) else "1q"


class Fuser2:
    """Mirror of the Rust Fuser (two-qubit blocks, dense only with >= 2 two-qubit gates)."""

    def __init__(self, n, cost):
        self.single: list[list[str] | None] = [None] * n  # pending 1q gate names
        self.owner: list[int | None] = [None] * n
        self.blocks = {}
        self.next = 0
        self.cost = cost

    def gate1(self, name, q):
        b = self.owner[q]
        if b is not None:
            self.blocks[b]["post"][q] = (self.blocks[b]["post"].get(q) or []) + [name]
        else:
            self.single[q] = (self.single[q] or []) + [name]

    def gate2(self, name, a, b):
        oa, ob = self.owner[a], self.owner[b]
        if oa is not None and oa == ob:
            self.blocks[oa]["n2q"] += 1
            return
        self.flush_block(a)
        self.flush_block(b)
        pre = {q: self.single[q] for q in (a, b) if self.single[q]}
        for q in (a, b):
            self.single[q] = None
        self.blocks[self.next] = {"qubits": (a, b), "n2q": 1, "first": name, "pre": pre, "post": {}}
        self.owner[a] = self.owner[b] = self.next
        self.next += 1

    def flush_block(self, q):
        b = self.owner[q]
        if b is None:
            return
        blk = self.blocks.pop(b)
        for x in blk["qubits"]:
            self.owner[x] = None
        if blk["n2q"] >= 2:
            self.cost.add("dense4", blk["qubits"])
            return
        for x, names in blk["pre"].items():
            self.cost.add(single_kind(names), (x,))
        self.cost.add(blk["first"], blk["qubits"])
        for x, names in blk["post"].items():
            self.single[x] = names

    def flush_qubit(self, q):
        self.flush_block(q)
        if self.single[q]:
            self.cost.add(single_kind(self.single[q]), (q,))
            self.single[q] = None

    def flush_all(self):
        for q in range(len(self.owner)):
            self.flush_qubit(q)


def run2(ops, n):
    c = Cost()
    f = Fuser2(n, c)
    for name, qs in ops:
        (f.gate1 if len(qs) == 1 else f.gate2)(name, *qs)
    f.flush_all()
    return c


def run3(ops, n, metric):
    """Greedy three-qubit blocks; at flush, the cheaper (by `metric`) of dense8 or a
    replay of the block's ops through the two-qubit fuser."""
    total = Cost()
    owner: list[int | None] = [None] * n
    blocks = {}
    single: list[list[str] | None] = [None] * n
    nid = [0]

    def replay_cost(block_ops, qubits):
        sub = Cost()
        f = Fuser2(n, sub)
        for name, qs in block_ops:
            (f.gate1 if len(qs) == 1 else f.gate2)(name, *qs)
        # Trailing single-qubit work would stay pending in the real fuser; count it here.
        f.flush_all()
        return sub

    def flush_block(q):
        b = owner[q]
        if b is None:
            return
        blk = blocks.pop(b)
        for x in blk["qubits"]:
            owner[x] = None
        rep = replay_cost(blk["ops"], blk["qubits"])
        dense = Cost()
        dense.add("dense8" if len(blk["qubits"]) == 3 else "dense4")
        pick = dense if metric(dense) < metric(rep) else rep
        total.mem += pick.mem
        total.arith += pick.arith
        total.kernels += pick.kernels

    def flush_qubit(q):
        flush_block(q)
        if single[q]:
            total.add(single_kind(single[q]), (q,))
            single[q] = None

    for name, qs in ops:
        if len(qs) == 1:
            q = qs[0]
            if owner[q] is not None:
                blocks[owner[q]]["ops"].append((name, qs))
            else:
                single[q] = (single[q] or []) + [name]
            continue
        a, b = qs
        oa, ob = owner[a], owner[b]
        if oa is not None and oa == ob:
            blocks[oa]["ops"].append((name, qs))
            continue
        # Grow a 2-qubit block by one free qubit.
        grow, new = None, None
        if oa is not None and ob is None and len(blocks[oa]["qubits"]) == 2:
            grow, new = oa, b
        elif ob is not None and oa is None and len(blocks[ob]["qubits"]) == 2:
            grow, new = ob, a
        if grow is not None and new is not None:
            blk = blocks[grow]
            if single[new]:
                blk["ops"] = [(g, (new,)) for g in single[new]] + blk["ops"]
                single[new] = None
            blk["qubits"] = blk["qubits"] + (new,)
            owner[new] = grow
            blk["ops"].append((name, qs))
            continue
        flush_block(a)
        flush_block(b)
        pre = [(g, (q,)) for q in (a, b) for g in (single[q] or [])]
        single[a] = single[b] = None
        blocks[nid[0]] = {"qubits": (a, b), "ops": pre + [(name, qs)]}
        owner[a] = owner[b] = nid[0]
        nid[0] += 1
    for q in range(n):
        flush_qubit(q)
    return total


def qft(n):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(0.1 + 0.05 * q, q)
    qc.append(QFTGate(n), range(n))
    return qc


FAMILIES = [("random-d20", lambda n: random_circuit(n, 20, max_operands=2, seed=1000 + n)),
            ("qft", qft)]


def blocked_passes(log, c, reorder):
    """Memory passes when runs of kernels on qubits < c share one pass over the state.

    In order: maximal runs of consecutive local kernels. Reordered: kernels on
    disjoint qubits commute, so local kernels whose predecessors are done are pulled
    into the current run before the next non-local kernel (an optimistic bound)."""
    local = [all(q < c for q in qs) for _, qs, _, _ in log]
    if not reorder:
        total, run = 0.0, 0.0
        for (_, _, m, _), is_local in zip(log, local):
            if is_local:
                run += m
            else:
                total += min(run, 1.0) + m
                run = 0.0
        return total + min(run, 1.0), sum(local)
    # Dependencies: each kernel waits for the previous kernel on each of its qubits.
    preds = []
    last = {}
    for i, (_, qs, _, _) in enumerate(log):
        preds.append({last[q] for q in qs if q in last})
        for q in qs:
            last[q] = i
    succs = [[] for _ in log]
    waiting = [len(p) for p in preds]
    for i, p in enumerate(preds):
        for j in p:
            succs[j].append(i)
    ready = sorted(i for i in range(len(log)) if waiting[i] == 0)
    done = [False] * len(log)
    total, run = 0.0, 0.0

    def finish(i):
        done[i] = True
        for k in succs[i]:
            waiting[k] -= 1
            if waiting[k] == 0:
                ready.append(k)

    while ready:
        ready.sort()
        loc = [i for i in ready if local[i]]
        if loc:
            for i in loc:
                ready.remove(i)
                run += log[i][2]
                finish(i)
            continue
        i = ready.pop(0)
        total += min(run, 1.0) + log[i][2]
        run = 0.0
        finish(i)
    assert all(done)
    return total + min(run, 1.0), sum(local)


def main_blocking():
    chunks = (14, 16, 17, 18, 20)
    head = " | ".join(f"c={c} in order / reordered" for c in chunks)
    print(f"| circuit | n | kernels | local share at c=17 | passes now | {head} |")
    print("|" + "---|" * (5 + len(chunks)))
    for fam, build in FAMILIES:
        for n in (20, 22, 24, 26):
            ops = ops_of(transpile(build(n), basis_gates=BASIS, optimization_level=0))
            log = run2(ops, n).log
            now = sum(m for _, _, m, _ in log)
            cells = []
            share17 = 0
            for c in chunks:
                if c >= n:
                    cells.append("— (fits)")
                    continue
                seq, nloc = blocked_passes(log, c, reorder=False)
                reo, _ = blocked_passes(log, c, reorder=True)
                if c == 17:
                    share17 = nloc
                cells.append(f"{seq:.1f} / {reo:.1f}")
            print(f"| {fam} | {n} | {len(log)} | {share17 / len(log):.0%} | {now:.1f} | "
                  + " | ".join(cells) + " |")


def permutation_cost(k, batched):
    """Memory passes to exchange k high physical qubits with k low ones.

    Batched: one pass that moves every amplitude whose index changes, a share of
    1 - 2^-k of the state. Unbatched: k separate swap kernels of 0.5 each."""
    if k == 0:
        return 0.0
    return 1.0 - 2.0 ** -k if batched else 0.5 * k


def inorder(kernels, is_local, run):
    """In-order blocking of `kernels`, continuing an open run of `run` passes.
    Returns (closed passes, still-open run)."""
    total = 0.0
    for _, qs, m, _ in kernels:
        if is_local(qs):
            run += m
        else:
            total += min(run, 1.0) + m
            run = 0.0
    return total, run


def remap_traffic(log, n, c, perm_cost, remap=True, restore=True):
    """Traffic of in-order blocking with greedy qubit remapping.

    When a kernel touches a qubit mapped at or above c, the window starting there is
    the longest stretch of kernels touching at most c distinct qubits. The window is
    either run as plain in-order blocking under the current map, or preceded by a
    permutation (costed by `perm_cost(k)` for k moved qubits) that maps all its qubits
    below c, so it becomes one run; the cheaper of the two is taken. Evicted qubits are
    the local ones whose next use is farthest (Belady). With `restore`, the state is
    permuted back to the identity map at the end. `remap=False` is plain blocking.

    Returns (kernel passes, local work, permutation sizes, restored): out-of-cache
    passes of the kernels (a chunked run counts at most one), the summed weights of
    kernels that ran inside chunks (in-cache work), the number of qubits each
    permutation moved, and the number of high qubits the final restore moves."""
    phys = list(range(n))  # logical -> physical
    where = list(range(n))  # physical -> logical

    def is_local(qs):
        return all(phys[q] < c for q in qs)

    def next_use(q, start):
        for t in range(start, len(log)):
            if q in log[t][1]:
                return t
        return len(log)

    passes, local, run, sizes, i = 0.0, 0.0, 0.0, [], 0
    while i < len(log):
        if is_local(log[i][1]):
            run += log[i][2]
            local += log[i][2]
            i += 1
            continue
        if not remap:
            passes += min(run, 1.0) + log[i][2]
            run = 0.0
            i += 1
            continue
        window, j = set(), i
        while j < len(log) and len(window | set(log[j][1])) <= c:
            window |= set(log[j][1])
            j += 1
        need = sorted(q for q in window if phys[q] >= c)
        stay_closed, stay_open = inorder(log[i:j], is_local, run)
        win_mem = sum(m for _, _, m, _ in log[i:j])
        remap_cost = min(run, 1.0) + perm_cost(len(need)) + min(win_mem, 1.0)
        if remap_cost < stay_closed + min(stay_open, 1.0):
            victims = sorted((where[p] for p in range(c) if where[p] not in window),
                             key=lambda q: next_use(q, j), reverse=True)[:len(need)]
            for q, v in zip(need, victims):
                phys[q], phys[v] = phys[v], phys[q]
                where[phys[q]], where[phys[v]] = q, v
            passes += min(run, 1.0)
            run = win_mem
            local += win_mem
            sizes.append(len(need))
        else:
            for _, qs, m, _ in log[i:j]:
                if is_local(qs):
                    run += m
                    local += m
                else:
                    passes += min(run, 1.0) + m
                    run = 0.0
        i = j
    passes += min(run, 1.0)
    restored = sum(1 for q in range(n) if phys[q] != q and phys[q] >= c) if restore else 0
    return passes, local, sizes, restored


def remap_passes(log, n, c, batched, restore=True):
    """Memory passes of in-order blocking with greedy qubit remapping, permutations
    costed by `permutation_cost` (see `remap_traffic`). Returns (passes, number of
    permutations, qubits moved), the restore at the end not counted as a permutation."""
    cost = lambda k: permutation_cost(k, batched)  # noqa: E731
    passes, _, sizes, restored = remap_traffic(log, n, c, cost, restore=restore)
    return passes + sum(cost(k) for k in sizes) + cost(restored), len(sizes), sum(sizes)


def check_remap():
    """Hand-computed cases for remap_passes (n = 4, c = 2)."""
    k = lambda qs, m=1.0: ("1q", qs, m, 0.0)  # noqa: E731
    # Ten kernels on qubit 3 only: blocking costs 10; one permutation (0.5) and one
    # run (1.0), then restoring (0.5) costs 2.0.
    assert remap_passes([k((3,))] * 10, 4, 2, batched=True) == (2.0, 1, 1)
    # A single kernel on qubit 3: remapping (0.5 + 1 + restore 0.5) is not cheaper.
    assert remap_passes([k((3,))], 4, 2, batched=True) == (1.0, 0, 0)
    # Local kernels stay one run without permutations.
    assert remap_passes([k((0,)), k((1,)), k((0, 1))], 4, 2, batched=True) == (1.0, 0, 0)
    # Two windows ({2,3} then {0,1}), each long: batched permutations cost 0.75 each;
    # the second window restores the identity map, so no final restore.
    log = [k((2, 3))] * 5 + [k((0, 1))] * 5
    assert remap_passes(log, 4, 2, batched=True) == (3.5, 2, 4)
    assert remap_passes(log, 4, 2, batched=False) == (4.0, 2, 4)


def main_remap():
    check_remap()
    chunks = (14, 16, 18)
    head = " | ".join(f"c={c}: blocked / swaps / batched" for c in chunks)
    print(f"| circuit | n | passes now | {head} | permutations at c=16 |")
    print("|" + "---|" * (4 + len(chunks)))
    for fam, build in FAMILIES:
        for n in (20, 22, 24, 26, 28):
            ops = ops_of(transpile(build(n), basis_gates=BASIS, optimization_level=0))
            log = run2(ops, n).log
            now = sum(m for _, _, m, _ in log)
            cells, perms16 = [], ""
            for c in chunks:
                if c >= n:
                    cells.append("— (fits)")
                    continue
                blocked, _ = blocked_passes(log, c, reorder=False)
                swaps, _, _ = remap_passes(log, n, c, batched=False)
                batched, perms, moved = remap_passes(log, n, c, batched=True)
                if c == 16:
                    perms16 = f"{perms} ({moved} qubits)"
                cells.append(f"{blocked:.1f} / {swaps:.1f} / {batched:.1f}")
            print(f"| {fam} | {n} | {now:.1f} | " + " | ".join(cells) + f" | {perms16} |")


# Wall-clock inputs, all cores, i7-13650HX, chunk c = 16 (ms). Sources:
#   off: blocking off, chunk sweep (docs/benchmarks/cache-blocking.md, same run as
#        the c = 16 column there); blocked / swaps: docs/benchmarks/qubit-remapping.md
#        (one run per pair); swap_ms / pass_ms: tools/pass_costs.py (one swap(top, 3)
#        and one h(top) pass, blocking off).
MEASURED = {
    ("random-d20", 22): {"off": 612.0, "blocked": 466.3, "swaps": 352.8},
    ("random-d20", 24): {"off": 1896.8, "blocked": 1652.5, "swaps": 1238.3},
    ("qft", 22): {"off": 370.7, "blocked": 243.6, "swaps": 188.3},
    ("qft", 24): {"off": 2012.1, "blocked": 1286.7, "swaps": 977.5},
}
# Per-pass costs (ms), tools/pass_costs.py: one swap(top, 3); one h(top) pass with
# blocking off on all cores and on one thread; one h(0) pass inside chunks (in cache).
PASS_MS = {22: {"swap": 2.23, "pass": 2.52, "pass_1t": 4.32, "chunk": 1.02},
           24: {"swap": 10.67, "pass": 12.00, "pass_1t": 17.46, "chunk": 3.52}}
# Permutation designs, cost of one permutation in ms (k = qubits moved):
#   swaps    : today, one swap kernel per moved qubit;
#   in-place : one parallel pass over the state (needs `unsafe`: scattered pairs);
#   safe     : in place without `unsafe`, parallel only across groups of 2^k chunks,
#              of which there are 2^(n-c-k), often fewer than threads: bounded here
#              by one single-threaded pass;
#   gather   : out of place into a second state-sized buffer: read source,
#              read-for-ownership and write target, about 1.5 passes, 2x memory.
DESIGNS = [
    ("swaps", lambda ms, k: k * ms["swap"]),
    ("in-place", lambda ms, k: ms["pass"]),
    ("safe in-place", lambda ms, k: ms["pass_1t"]),
    ("gather", lambda ms, k: 1.5 * ms["pass"]),
]


def main_permutation():
    """Calibrated time model: T = alpha * kernel passes + beta * in-cache work +
    permutation time, with alpha, beta either fitted (alpha from the unblocked run,
    beta from the blocked one) or taken directly from tools/pass_costs.py. The
    measured swap variant checks both before they predict the other designs.

    The swaps cell compares with the measured swap time; every other design cell
    compares with the same model's swap prediction, so the two constant sets' errors
    largely cancel in that ratio."""
    check_remap()
    c = 16
    swaps_rule = lambda k: 0.5 * k  # noqa: E731  (the rule the implementation uses)
    batched_rule = lambda k: permutation_cost(k, batched=True)  # noqa: E731
    head = " | ".join(name for name, _ in DESIGNS)
    print(f"| circuit | n | constants | alpha / beta (ms) | off / blocked predicted | {head} |")
    print("|" + "---|" * (5 + len(DESIGNS)))
    for fam, build in FAMILIES:
        for n in (22, 24):
            m = MEASURED[(fam, n)]
            ms = PASS_MS[n]
            ops = ops_of(transpile(build(n), basis_gates=BASIS, optimization_level=0))
            log = run2(ops, n).log
            now = sum(w for _, _, w, _ in log)
            p_blk, l_blk, _, _ = remap_traffic(log, n, c, swaps_rule, remap=False)
            fit_alpha = m["off"] / now
            fit_beta = (m["blocked"] - fit_alpha * p_blk) / l_blk
            for label, alpha, beta in [("fitted", fit_alpha, fit_beta),
                                       ("direct", ms["pass"], ms["chunk"])]:
                cells, swaps_t = [], None
                for name, perm_ms in DESIGNS:
                    rule = swaps_rule if name == "swaps" else batched_rule
                    p, l, sizes, restored = remap_traffic(log, n, c, rule)
                    perms = sizes + ([restored] if restored else [])
                    t = alpha * p + beta * l + sum(perm_ms(ms, k) for k in perms)
                    if swaps_t is None:
                        swaps_t = t
                        cells.append(f"{t:.0f} ({(t / m['swaps'] - 1) * 100:+.0f} % vs measured)")
                    else:
                        cells.append(f"{t:.0f} ({(t / swaps_t - 1) * 100:+.0f} %)")
                off = alpha * now
                blk = alpha * p_blk + beta * l_blk
                print(f"| {fam} | {n} | {label} | {alpha:.2f} / {beta:.2f} "
                      f"| {off:.0f} / {blk:.0f} (measured {m['off']:.0f} / {m['blocked']:.0f}) | "
                      + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description="Fusion and cache-blocking cost models.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--blocking", action="store_true", help="model cache blocking")
    mode.add_argument("--remap", action="store_true", help="model qubit remapping")
    mode.add_argument("--permutation", action="store_true",
                      help="calibrated time model of batched permutations")
    args = parser.parse_args()
    if args.blocking:
        return main_blocking()
    if args.remap:
        return main_remap()
    if args.permutation:
        return main_permutation()
    print("| circuit | n | model | kernels | memory (passes) | arith (cmul/amp) |")
    print("|---|---|---|---|---|---|")
    for fam, build in FAMILIES:
        for n in (18, 20, 22):
            ops = ops_of(transpile(build(n), basis_gates=BASIS, optimization_level=0))
            c2 = run2(ops, n)
            c3m = run3(ops, n, metric=lambda c: (c.mem, c.arith))
            c3a = run3(ops, n, metric=lambda c: (c.arith, c.mem))
            for label, c in [("2q (current)", c2), ("3q, memory-first", c3m), ("3q, arith-first", c3a)]:
                print(f"| {fam} | {n} | {label} | {c.kernels} | {c.mem:.1f} | {c.arith:.1f} |")


if __name__ == "__main__":
    sys.exit(main())
