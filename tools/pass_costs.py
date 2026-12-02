"""Measure the cost of one kernel pass and one swap pass on the state vector.

Written for issue #27 (batched permutation model; results in
docs/benchmarks/batched-permutation-model.md). Each circuit repeats one gate R times
with fusion off, so every gate is its own kernel; the time of an empty circuit
(allocation plus the final identity expectation pass) is subtracted and the rest is
divided by R:

- 1q high       : h on the top qubit, blocking off -> one out-of-cache full pass
- 1q low        : h on qubit 0, blocking off       -> one out-of-cache full pass
- 1q low, chunk : h on qubit 0, blocking on        -> one in-cache pass (run in chunks)
- swap high-low : swap(top, 3), blocking off       -> one remap swap (moves half the state)
- swap low-low  : swap(2, 3), blocking off         -> the same kernel on low qubits

    .venv-fixtures/bin/python -I tools/pass_costs.py
"""
import statistics
import time

import qcore

REPEATS = 40


def median(fn, k):
    fn()
    out = []
    for _ in range(k):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


def build(n, gate):
    c = qcore.Circuit(n)
    for _ in range(REPEATS):
        gate(c)
    return c


def main():
    cases = [
        ("1q high", lambda n: (lambda c: c.h(n - 1)), 0),
        ("1q low", lambda n: (lambda c: c.h(0)), 0),
        ("1q low, chunk", lambda n: (lambda c: c.h(0)), None),
        ("swap high-low", lambda n: (lambda c: c.swap(n - 1, 3)), 0),
        ("swap low-low", lambda n: (lambda c: c.swap(2, 3)), 0),
    ]
    print("| n | threads | " + " | ".join(f"{name} (ms/pass)" for name, _, _ in cases) + " |")
    print("|---|---|" + "---|" * len(cases))
    for n in (22, 24):
        for parallel in (True, False):
            k = 7 if n == 22 else 5
            ident = [("I" * n, 1.0)]
            empty = qcore.Circuit(n)
            base = median(lambda: qcore.expectation(empty, ident, parallel=parallel), k)
            cells = []
            for _, gate, block in cases:
                c = build(n, gate(n))
                t = median(lambda: qcore.expectation(c, ident, fuse=False, parallel=parallel,
                                                     block_qubits=block, remap=False), k)
                cells.append(f"{(t - base) / REPEATS * 1e3:.2f}")
            print(f"| {n} | {'all' if parallel else '1'} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
