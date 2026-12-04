"""An error-correction game and Monte Carlo study on Q-Core stabilizer sessions.

Two codes, both CSS and both measured with ancillas, mid-circuit measurement and reset:

- the distance-d **repetition code** (bit flips only): Z_i Z_{i+1} checks;
- the distance-d **rotated surface code** (d odd): X and Z plaquette checks.

Subcommands (run with `--help` for options):

    python qec_game.py demo                          # a scripted tour of everything below
    python qec_game.py repetition -d 5 --flip 1@0 --flip 2@1
    python qec_game.py surface -d 3 --flip X4@0 --flip Z0@1
    python qec_game.py montecarlo --code repetition -d 3 5 7 --shots 2000

The game drives one live `qcore.Session(method="stabilizer")`: the player (and,
with `--p`, a noise model) flips qubits between syndrome rounds, exact peeks show
which checks fire before the ancillas measure them, the decoder proposes a
correction, and a peek of the logical operator says whether the logical qubit
survived before the data qubits are measured.

The Monte Carlo mode compiles a whole memory experiment into one `Circuit` and
samples it with `qcore.run(..., method="stabilizer")`: every shot is one bitstring
holding all syndrome rounds and the final data readout, and identical bitstrings
are decoded once.

The decoders are plain Python: a lookup table (code capacity, one round) and a
minimum-weight matching on the space-time detector graph (exact up to
`EXACT_MATCHING_LIMIT` detection events, greedy beyond). This is a classical
simulation for learning and testing; the numbers it prints are not hardware
claims.
"""

import argparse
import itertools
import math
import sys
from dataclasses import dataclass
from functools import lru_cache

import qcore

EXACT_MATCHING_LIMIT = 20
"""Above this many detection events in one cluster the matching decoder pairs greedily."""


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Code:
    """A CSS code laid out on data qubits `0..num_data-1` followed by one ancilla per check.

    `z_checks` measure products of Z (they detect X errors); `x_checks` products of X
    (they detect Z errors). Ancillas: Z checks first, then X checks.
    """

    name: str
    distance: int
    num_data: int
    z_checks: tuple
    x_checks: tuple
    logical_z: tuple
    logical_x: tuple
    width: int  # data qubits per printed row

    @property
    def num_checks(self):
        return len(self.z_checks) + len(self.x_checks)

    @property
    def num_qubits(self):
        return self.num_data + self.num_checks

    def z_ancilla(self, i):
        return self.num_data + i

    def x_ancilla(self, i):
        return self.num_data + len(self.z_checks) + i


def repetition_code(d):
    """Bit-flip repetition code: d data qubits, checks Z_i Z_{i+1}."""
    if d < 2:
        raise ValueError("distance must be at least 2")
    return Code(
        name="repetition",
        distance=d,
        num_data=d,
        z_checks=tuple((i, i + 1) for i in range(d - 1)),
        x_checks=(),
        logical_z=(0,),
        logical_x=tuple(range(d)),
        width=d,
    )


def surface_code(d):
    """Rotated surface code, d odd: data qubit (r, c) is index r*d + c.

    A plaquette sits at each corner point (i, j), 0 <= i, j <= d, and touches the
    existing data qubits among (i-1, j-1), (i-1, j), (i, j-1), (i, j). Bulk plaquettes
    alternate X ((i+j) even) and Z ((i+j) odd); top and bottom boundaries keep the
    weight-2 X plaquettes, left and right the weight-2 Z plaquettes. Z_L is a row of
    Z, X_L a column of X.
    """
    if d < 3 or d % 2 == 0:
        raise ValueError("surface-code distance must be odd and at least 3")
    z_checks, x_checks = [], []
    for i in range(d + 1):
        for j in range(d + 1):
            support = tuple(
                r * d + c
                for r, c in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j))
                if 0 <= r < d and 0 <= c < d
            )
            is_x = (i + j) % 2 == 0
            if len(support) == 4:
                (x_checks if is_x else z_checks).append(support)
            elif len(support) == 2:
                horizontal_edge = i in (0, d)
                if horizontal_edge and is_x:
                    x_checks.append(support)
                elif not horizontal_edge and not is_x:
                    z_checks.append(support)
    return Code(
        name="surface",
        distance=d,
        num_data=d * d,
        z_checks=tuple(z_checks),
        x_checks=tuple(x_checks),
        logical_z=tuple(range(d)),  # row 0
        logical_x=tuple(r * d for r in range(d)),  # column 0
        width=d,
    )


def make_code(name, d):
    return repetition_code(d) if name == "repetition" else surface_code(d)


def check_code(code):
    """Raises if checks or logicals do not commute as a CSS code needs."""
    for zc in code.z_checks:
        for xc in code.x_checks:
            if len(set(zc) & set(xc)) % 2:
                raise AssertionError(f"Z check {zc} anticommutes with X check {xc}")
    for xc in code.x_checks:
        if len(set(code.logical_z) & set(xc)) % 2:
            raise AssertionError("logical Z anticommutes with an X check")
    for zc in code.z_checks:
        if len(set(code.logical_x) & set(zc)) % 2:
            raise AssertionError("logical X anticommutes with a Z check")
    if len(set(code.logical_x) & set(code.logical_z)) % 2 == 0:
        raise AssertionError("logical X and Z must anticommute")


# ---------------------------------------------------------------------------
# Circuits and noise
# ---------------------------------------------------------------------------


def pauli_label(n, ops):
    """A Qiskit-order Pauli label (rightmost character = qubit 0) from `{qubit: "X"|"Y"|"Z"}`."""
    chars = ["I"] * n
    for q, p in ops.items():
        chars[n - 1 - q] = p
    return "".join(chars)


def append_round(circuit, code, clbit_offset):
    """One syndrome round: every data qubit idles (a `delay`, where noise strikes), then
    each Z check and each X check is measured into its own ancilla and clbit."""
    for q in range(code.num_data):
        circuit.delay(0, q)
    for i, check in enumerate(code.z_checks):
        a = code.z_ancilla(i)
        circuit.reset(a)
        for q in check:
            circuit.cx(q, a)
        circuit.measure(a, clbit_offset + i)
    for i, check in enumerate(code.x_checks):
        a = code.x_ancilla(i)
        circuit.reset(a)
        circuit.h(a)
        for q in check:
            circuit.cx(a, q)
        circuit.h(a)
        circuit.measure(a, clbit_offset + len(code.z_checks) + i)


def round_circuit(code):
    c = qcore.Circuit(code.num_qubits, code.num_checks)
    append_round(c, code, 0)
    return c


def encode_circuit(code, logical):
    """|0_L> (or |1_L>): all data in |0> is already a Z_L eigenstate of both codes; the
    X checks become deterministic after the first round. `logical=1` applies X_L."""
    c = qcore.Circuit(code.num_qubits)
    if logical:
        for q in code.logical_x:
            c.x(q)
    return c


def memory_circuit(code, rounds, logical=0):
    """A full Z-basis memory experiment: encode, `rounds` syndrome rounds, measure data.

    Clbits: round r, check k at `r * num_checks + k` (Z checks first), then data qubit
    q at `rounds * num_checks + q`."""
    c = qcore.Circuit(code.num_qubits, rounds * code.num_checks + code.num_data)
    if logical:
        for q in code.logical_x:
            c.x(q)
    for r in range(rounds):
        append_round(c, code, r * code.num_checks)
    for q in range(code.num_data):
        c.measure(q, rounds * code.num_checks + q)
    return c


def noise_model(code, p, p_meas=None):
    """Phenomenological noise: each data qubit, each round, gets a bit flip with
    probability `p` (repetition code) or X, Y, Z with `p/3` each (surface code), and
    every measurement is misread with probability `p_meas` (default `p`)."""
    noise = qcore.NoiseModel()
    if p > 0:
        if code.name == "repetition":
            noise.add_pauli([("X", p)], gates=["delay"])
        else:
            noise.add_pauli([("X", p / 3), ("Y", p / 3), ("Z", p / 3)], gates=["delay"])
    p_meas = p if p_meas is None else p_meas
    if p_meas > 0:
        noise.add_readout(p_meas, p_meas)
    return noise


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------


class LookupDecoder:
    """Syndrome -> minimum-weight correction, by enumerating error sets by weight."""

    def __init__(self, checks, num_data):
        self.checks = checks
        self.table = {}
        total = 2 ** len(checks)
        for w in range(num_data + 1):
            for errs in itertools.combinations(range(num_data), w):
                self.table.setdefault(self.syndrome(errs), frozenset(errs))
            if len(self.table) == total:
                break

    def syndrome(self, errs):
        e = set(errs)
        return tuple(len(e & set(c)) % 2 for c in self.checks)

    def decode(self, syndrome):
        return self.table[tuple(syndrome)]


class MatchingDecoder:
    """Minimum-weight matching of detection events `(time, check)` on the detector graph.

    Space: a data qubit is an edge between the (one or two) checks it touches; qubits
    touched by one check lead to a shared boundary node. Time: one unit per round
    (a measurement error). Distances are shortest paths; the correction is the XOR of
    the data qubits along the spatial part of every matched path.
    """

    def __init__(self, checks, num_data):
        self.m = len(checks)
        boundary = self.m
        adj = {v: [] for v in range(self.m + 1)}
        for q in range(num_data):
            touching = [i for i, c in enumerate(checks) if q in c]
            if len(touching) == 2:
                a, b = touching
            elif len(touching) == 1:
                a, b = touching[0], boundary
            else:
                continue
            adj[a].append((b, q))
            adj[b].append((a, q))
        self.dist, self.path = {}, {}
        for s in adj:
            dist, path, frontier = {s: 0}, {s: frozenset()}, [s]
            while frontier:
                nxt = []
                for v in frontier:
                    for u, q in adj[v]:
                        if u not in dist:
                            dist[u] = dist[v] + 1
                            path[u] = path[v] ^ {q}
                            nxt.append(u)
                frontier = nxt
            for t in dist:
                self.dist[s, t] = dist[t]
                self.path[s, t] = path[t]

    def _pair_cost(self, a, b):
        return self.dist[a[1], b[1]] + abs(a[0] - b[0])

    def _boundary_cost(self, a):
        return self.dist[a[1], self.m]

    def match(self, events):
        """Pairs as `(i, j)` event indices, `j is None` for the boundary; and the total weight."""
        events = list(events)
        # A pair is only worth matching if it is cheaper than sending both events to the
        # boundary, so the optimum splits into the connected clusters of such pairs.
        cluster = list(range(len(events)))

        def root(i):
            while cluster[i] != i:
                cluster[i] = cluster[cluster[i]]
                i = cluster[i]
            return i

        for i, j in itertools.combinations(range(len(events)), 2):
            a, b = events[i], events[j]
            if self._pair_cost(a, b) < self._boundary_cost(a) + self._boundary_cost(b):
                cluster[root(i)] = root(j)
        groups = {}
        for i in range(len(events)):
            groups.setdefault(root(i), []).append(i)
        pairs, total = [], 0
        for members in groups.values():
            sub = [events[i] for i in members]
            solve = self._greedy if len(sub) > EXACT_MATCHING_LIMIT else self._exact
            sub_pairs, cost = solve(sub)
            total += cost
            pairs += [(members[i], None if j is None else members[j]) for i, j in sub_pairs]
        return pairs, total

    def _exact(self, events):
        """Exact minimum weight by dynamic programming over subsets; it only tries pairs
        cheaper than two boundary matches (no optimum needs the others)."""
        k = len(events)
        useful = [
            sum(
                1 << j
                for j in range(k)
                if j != i
                and self._pair_cost(events[i], events[j])
                < self._boundary_cost(events[i]) + self._boundary_cost(events[j])
            )
            for i in range(k)
        ]

        @lru_cache(maxsize=None)
        def best(mask):
            if mask == 0:
                return 0, ()
            i = (mask & -mask).bit_length() - 1
            rest = mask & ~(1 << i)
            cost, pairs = best(rest)
            choice = (cost + self._boundary_cost(events[i]), ((i, None),) + pairs)
            m = rest & useful[i]
            while m:
                j = (m & -m).bit_length() - 1
                m &= m - 1
                cost, pairs = best(rest & ~(1 << j))
                cost += self._pair_cost(events[i], events[j])
                if cost < choice[0]:
                    choice = (cost, ((i, j),) + pairs)
            return choice

        cost, pairs = best((1 << k) - 1)
        return list(pairs), cost

    def _greedy(self, events):
        left = set(range(len(events)))
        pairs, total = [], 0
        while left:
            options = [(self._boundary_cost(events[i]), i, None) for i in left]
            options += [
                (self._pair_cost(events[i], events[j]), i, j)
                for i, j in itertools.combinations(sorted(left), 2)
            ]
            cost, i, j = min(options, key=lambda o: (o[0], o[1], -1 if o[2] is None else o[2]))
            pairs.append((i, j))
            total += cost
            left.discard(i)
            left.discard(j)
        return pairs, total

    def decode(self, events):
        """The data qubits to flip for these detection events."""
        events = list(events)
        pairs, _ = self.match(events)
        correction = frozenset()
        for i, j in pairs:
            target = self.m if j is None else events[j][1]
            correction ^= self.path[events[i][1], target]
        return correction


def detection_events(rounds_syndromes, final_syndrome=None):
    """`(time, check)` where a check's value changed from the previous round (round 0 is
    compared with 0; the optional final syndrome, computed from the data readout, is time
    `len(rounds_syndromes)`)."""
    history = list(rounds_syndromes) + ([final_syndrome] if final_syndrome is not None else [])
    events, prev = [], [0] * (len(history[0]) if history else 0)
    for t, syn in enumerate(history):
        events += [(t, i) for i, (a, b) in enumerate(zip(prev, syn)) if a != b]
        prev = syn
    return events


def parity(bits, support):
    return sum(bits[q] for q in support) % 2


# ---------------------------------------------------------------------------
# The game: one live stabilizer session
# ---------------------------------------------------------------------------


def parse_flip(text, code):
    """`"q@r"` (X on data qubit q before round r) or `"Pq@r"` with P in X, Y, Z."""
    try:
        spec, at = text.split("@")
        pauli = spec[0].upper() if spec[0].isalpha() else "X"
        q = int(spec[1:] if spec[0].isalpha() else spec)
        r = int(at)
    except (ValueError, IndexError):
        raise ValueError(f"bad flip {text!r}: use q@round or Pq@round, e.g. 3@0 or Z4@1")
    if pauli not in "XYZ" or not 0 <= q < code.num_data:
        raise ValueError(f"bad flip {text!r}: Pauli X/Y/Z on data qubit 0..{code.num_data - 1}")
    if code.name == "repetition" and pauli != "X":
        raise ValueError("the repetition code here corrects bit flips (X) only")
    return pauli, q, r


@dataclass
class GameResult:
    syndromes: list  # per round: Z-check bits then X-check bits
    correction_x: frozenset  # data qubits to flip with X
    correction_z: frozenset  # data qubits to flip with Z
    logical_before: float  # <Z_L> (sign-adjusted for the encoded bit) before correcting
    logical_after: float
    restored: bool  # every check reads its reference value after correcting
    readout: int  # the decoded logical bit from measuring the data
    won: bool


def _one_qubit(pauli):
    c = qcore.Circuit(1)
    {"X": c.x, "Y": c.y, "Z": c.z}[pauli](0)
    return c


# One-qubit Pauli circuits, applied to any session qubit with `apply(..., qubits=[q])`.
PAULI = {pauli: _one_qubit(pauli) for pauli in "XYZ"}


def play(code, flips=(), rounds=3, logical=0, p=0.0, seed=0, decoder="matching", out=print):
    """Plays one game and returns a `GameResult`; `out` receives the narration."""
    check_code(code)
    noise = noise_model(code, p, p_meas=0.0) if p > 0 else None
    s = qcore.Session(code.num_qubits, seed=seed, method="stabilizer", noise=noise)
    s.apply(encode_circuit(code, logical))
    n = code.num_qubits
    z_labels = [pauli_label(n, {q: "Z" for q in c}) for c in code.z_checks]
    x_labels = [pauli_label(n, {q: "X" for q in c}) for c in code.x_checks]
    zl_label = pauli_label(n, {q: "Z" for q in code.logical_z})
    sign = -1 if logical else 1
    rnd = round_circuit(code)
    by_round = {}
    for pauli, q, r in flips:
        by_round.setdefault(r, []).append((pauli, q))

    out(f"{code.name} code, d={code.distance}: {code.num_data} data + {code.num_checks} ancilla qubits, "
        f"logical |{logical}>, {rounds} rounds" + (f", random data noise p={p}" if p else ""))
    syndromes = []
    for r in range(rounds):
        injected = by_round.get(r, [])
        if injected:
            for pauli, q in injected:
                s.apply(PAULI[pauli], qubits=[q])
            out(f"  round {r}: player flips " + ", ".join(f"{pa}{q}" for pa, q in injected))
        # Exact peek before measuring: which checks would fire (<S> = -1)? Round 0's
        # X checks are still random (<S> = 0) because |0...0> is not their eigenstate.
        peek = [s.expectation([(lab, 1.0)]) for lab in z_labels + x_labels]
        bits = [int(b) for b in s.apply(rnd)]
        syndromes.append(bits)
        out(f"  round {r}: peek <S> = {fmt_values(peek)}  ->  measured {fmt_syndrome(code, bits)}")
    if any(r >= rounds for r in by_round):
        out("  (flips scheduled after the last round are ignored)")

    nz = len(code.z_checks)
    z_hist = [b[:nz] for b in syndromes]
    x_hist = [b[nz:] for b in syndromes]
    if decoder == "lookup":
        corr_x = LookupDecoder(code.z_checks, code.num_data).decode(z_hist[-1])
        corr_z = (
            LookupDecoder(code.x_checks, code.num_data).decode(_xor(x_hist[-1], x_hist[0]))
            if code.x_checks and rounds > 1
            else frozenset()
        )
    else:
        corr_x = MatchingDecoder(code.z_checks, code.num_data).decode(detection_events(z_hist))
        # X checks are random in round 0, so their events start from round 0's values.
        corr_z = (
            MatchingDecoder(code.x_checks, code.num_data).decode(
                [(t + 1, i) for t, i in detection_events([_xor(h, x_hist[0]) for h in x_hist[1:]])]
            )
            if code.x_checks
            else frozenset()
        )
    out(f"  decoder ({decoder}): X on {sorted(corr_x) or 'nothing'}"
        + (f", Z on {sorted(corr_z) or 'nothing'}" if code.x_checks else ""))
    if code.name == "surface" and code.distance <= 5:
        out(grid(code, flips, corr_x, corr_z))

    before = sign * s.expectation([(zl_label, 1.0)])
    for q in sorted(corr_x):
        s.apply(PAULI["X"], qubits=[q])
    for q in sorted(corr_z):
        s.apply(PAULI["Z"], qubits=[q])
    after = sign * s.expectation([(zl_label, 1.0)])
    # Z checks should read +1 again; X checks their (random) round-0 values.
    reference = [1] * nz + [-1 if b else 1 for b in x_hist[0]]
    restored = all(
        s.expectation([(lab, 1.0)]) == ref for lab, ref in zip(z_labels + x_labels, reference)
    )
    out(f"  peek <Z_L> (sign of logical |{logical}>): before correction {before:+.0f}, "
        f"after {after:+.0f}; every check back to its reference: {restored}")

    data = [int(s.measure(q)) for q in range(code.num_data)]
    readout = parity(data, code.logical_z)
    won = readout == logical
    out(f"  data readout {''.join(map(str, data))} -> logical {readout}: "
        + ("the logical qubit survived" if won else "LOGICAL ERROR"))
    return GameResult(syndromes, corr_x, corr_z, before, after, restored, readout, won)


def _xor(a, b):
    return [x ^ y for x, y in zip(a, b)]


def fmt_values(values):
    return " ".join("+" if v > 0.5 else "-" if v < -0.5 else "?" for v in values)


def fmt_syndrome(code, bits):
    nz = len(code.z_checks)
    z = "".join(map(str, bits[:nz]))
    return f"Z checks {z}" + (f" | X checks {''.join(map(str, bits[nz:]))}" if code.x_checks else "")


def grid(code, flips, corr_x, corr_z):
    """The data qubits as a d x d grid: player errors (lower case) and corrections (upper)."""
    err = {}
    for pauli, q, _ in flips:
        err[q] = pauli.lower()
    rows = []
    for r in range(code.distance):
        cells = []
        for c in range(code.distance):
            q = r * code.distance + c
            fix = ("X" if q in corr_x else "") + ("Z" if q in corr_z else "")
            cells.append(f"{q:>2}:{err.get(q, '.')}{fix or '.':<2}")
        rows.append("    " + "  ".join(cells))
    return "  grid (qubit:error correction)\n" + "\n".join(rows)


# ---------------------------------------------------------------------------
# Monte Carlo: logical vs physical error rate
# ---------------------------------------------------------------------------


def decode_memory_shot(code, rounds, bits, decoder, logical=0):
    """True if the decoder fails on one shot of `memory_circuit` (bits in clbit order)."""
    nc, nz = code.num_checks, len(code.z_checks)
    z_hist = [bits[r * nc : r * nc + nz] for r in range(rounds)]
    data = bits[rounds * nc : rounds * nc + code.num_data]
    final = [parity(data, c) for c in code.z_checks]
    correction = decoder.decode(detection_events(z_hist, final))
    fixed = list(data)
    for q in correction:
        fixed[q] ^= 1
    if any(parity(fixed, c) for c in code.z_checks):
        raise AssertionError("decoder left a nonzero syndrome")
    return parity(fixed, code.logical_z) != logical


def logical_error_rate(code, p, shots, seed=0, rounds=None):
    """Samples `memory_circuit` with `qcore.run` and returns `(failures, shots)`."""
    rounds = code.distance if rounds is None else rounds
    circuit = memory_circuit(code, rounds)
    counts = qcore.run(circuit, shots, seed=seed, noise=noise_model(code, p), method="stabilizer")
    decoder = MatchingDecoder(code.z_checks, code.num_data)
    failures = 0
    for key, k in counts.items():
        bits = [int(ch) for ch in reversed(key)]  # highest clbit first in the key
        failures += k * decode_memory_shot(code, rounds, bits, decoder)
    return failures, shots


def threshold_table(code_name, distances, ps, shots, seed=0, out=print):
    """Prints logical error rates per (d, p) and returns `{(d, p): rate}`."""
    rates = {}
    out(f"{code_name} code memory, d rounds, phenomenological noise (data p, readout p), "
        f"{shots} shots each")
    out("  p      " + "".join(f"  {'d=' + str(d):<17}" for d in distances))
    for p in ps:
        cells = []
        for d in distances:
            fails, n = logical_error_rate(make_code(code_name, d), p, shots, seed=seed)
            rate = fails / n
            rates[d, p] = rate
            sd = math.sqrt(max(rate * (1 - rate), 1.0 / n) / n)
            cells.append(f"  {rate:.4f} +-{sd:.4f}  ")
        out(f"  {p:<6.3f} " + "".join(cells))
    return rates


def threshold_verdict(rates, distances, ps, shots):
    """One line comparing the largest with the smallest distance at the lowest and the
    highest p, in standard errors; |difference| < 2 standard errors is "not resolved"."""
    small, large = min(distances), max(distances)
    parts = []
    for p, want in ((min(ps), "helps"), (max(ps), "hurts")):
        a, b = rates[small, p], rates[large, p]
        se = math.sqrt((max(a * (1 - a), 1 / shots) + max(b * (1 - b), 1 / shots)) / shots)
        z = (a - b) / se  # > 0: the larger code fails less
        seen = "helps" if z >= 2 else "hurts" if z <= -2 else "not resolved"
        parts.append(f"p={p}: d={large} vs d={small} {z:+.1f} se -> {seen} (expected: {want})")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def demo(out=print):
    """A short scripted tour; deterministic for a given Q-Core version."""
    out("== 1. Repetition code: the player flips two qubits, the decoder undoes them ==")
    rep = repetition_code(5)
    play(rep, [parse_flip("1@0", rep), parse_flip("3@1", rep)], rounds=3, seed=1, out=out)
    out("\n== 2. The same flips spread over rounds are caught one by one ==")
    play(rep, [parse_flip(f, rep) for f in ("0@0", "1@0", "2@1")], rounds=3, seed=1, out=out)
    out("\n== 3. Three of five bits flipped at once: the decoder picks the wrong side ==")
    play(rep, [parse_flip(f, rep) for f in ("0@0", "1@0", "2@0")], rounds=3, seed=1, out=out)
    out("\n== 4. Surface code d=3, one round, lookup decoder ==")
    s3 = surface_code(3)
    play(s3, [parse_flip("X4@0", s3)], rounds=1, seed=2, decoder="lookup", out=out)
    out("\n== 5. Surface code d=3: an X and a Z error, matching over three rounds ==")
    play(s3, [parse_flip("X2@1", s3), parse_flip("Z6@1", s3)], rounds=3, seed=2, out=out)
    out("\n== 6. Surface code d=5 with random noise p=0.02 ==")
    play(surface_code(5), [], rounds=3, logical=1, p=0.02, seed=5, out=out)
    out("\n== 7. Monte Carlo: logical vs physical error rate (+- one standard error) ==")
    for name, ds, ps in (("repetition", (3, 5, 7), (0.02, 0.2)), ("surface", (3, 5), (0.005, 0.1))):
        rates = threshold_table(name, ds, ps, shots=2000, seed=11, out=out)
        out("  " + threshold_verdict(rates, ds, ps, 2000))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Error-correction game and Monte Carlo on Q-Core.")
    sub = parser.add_subparsers(dest="mode")
    sub.add_parser("demo", help="a scripted tour (default)")
    for name in ("repetition", "surface"):
        g = sub.add_parser(name, help=f"play one {name}-code game")
        g.add_argument("-d", "--distance", type=int, default=5 if name == "repetition" else 3)
        g.add_argument("-r", "--rounds", type=int, default=3)
        g.add_argument("--flip", action="append", default=[],
                       help="q@round or Pq@round (P in X, Y, Z), repeatable")
        g.add_argument("--logical", type=int, choices=(0, 1), default=0)
        g.add_argument("--p", type=float, default=0.0, help="random data-error rate per round")
        g.add_argument("--decoder", choices=("matching", "lookup"), default="matching")
        g.add_argument("--seed", type=int, default=0)
    mc = sub.add_parser("montecarlo", help="logical vs physical error rate table")
    mc.add_argument("--code", choices=("repetition", "surface"), default="repetition")
    mc.add_argument("-d", "--distances", type=int, nargs="+",
                    help="default 3 5 7 (repetition), 3 5 (surface)")
    mc.add_argument("--ps", type=float, nargs="+",
                    help="default 0.01 0.03 0.1 0.2 0.3 (repetition), 0.005 0.01 0.02 0.05 0.1 (surface)")
    mc.add_argument("--shots", type=int, default=2000)
    mc.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    try:
        if args.mode in (None, "demo"):
            demo()
        elif args.mode == "montecarlo":
            surface = args.code == "surface"
            args.distances = args.distances or ([3, 5] if surface else [3, 5, 7])
            args.ps = args.ps or ([0.005, 0.01, 0.02, 0.05, 0.1] if surface else [0.01, 0.03, 0.1, 0.2, 0.3])
            rates = threshold_table(args.code, args.distances, args.ps, args.shots, args.seed)
            print(threshold_verdict(rates, args.distances, args.ps, args.shots))
        else:
            code = make_code(args.mode, args.distance)
            flips = [parse_flip(f, code) for f in args.flip]
            play(code, flips, args.rounds, args.logical, args.p, args.seed, args.decoder)
    except ValueError as err:
        parser.exit(2, f"error: {err}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
