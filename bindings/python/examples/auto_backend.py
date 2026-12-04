"""Let Q-Core pick the backend, then reproduce the run explicitly."""

import qcore


def chain(n):
    c = qcore.Circuit(n, n)
    for q in range(n):
        c.ry(0.3, q)
    for q in range(n - 1):
        c.rzz(0.5, q, q + 1)
    c.measure_all()
    return c


def ghz(n):
    c = qcore.Circuit(n, n)
    c.h(0)
    for q in range(1, n):
        c.cx(q - 1, q)
    c.measure_all()
    return c


for name, circuit in [("ghz(50)", ghz(50)), ("chain(8)", chain(8)), ("chain(60)", chain(60))]:
    counts, method = qcore.run_auto(circuit, 200, seed=3)
    same = counts == qcore.run(circuit, 200, seed=3, method=method)
    print(f"{name}: {method}, reproduced explicitly: {same}")
