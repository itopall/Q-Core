"""One qubit of a 144-qubit grid by Pauli propagation, and how far to trust the value."""

import qcore

SIDE = 12  # a 12 x 12 grid
N = SIDE * SIDE
CENTRE = (SIDE // 2) * SIDE + SIDE // 2


def kicked_ising(steps, kick):
    """Per step an Rx on every qubit and an Rzz on every pair of neighbours."""
    c = qcore.Circuit(N)
    for _ in range(steps):
        for q in range(N):
            c.rx(kick, q)
        for q in range(N):
            if q % SIDE < SIDE - 1:
                c.rzz(0.4, q, q + 1)
            if q + SIDE < N:
                c.rzz(0.4, q, q + SIDE)
    return c


def show(name, circuit, **options):
    p = qcore.pauli_propagation(circuit, [("Z", [CENTRE], 1.0)], **options)
    if p["error_bound"] == 0:
        trust = "nothing was dropped"
    elif p["bound_is_informative"]:
        trust = f"error bound {p['error_bound']:.2g}"
    else:
        trust = "error not known"
    print(f"{name}: {p['value']:.4f}, {trust} ({p['peak_terms']} strings)")


show("2 steps", kicked_ising(2, 0.5), min_coeff=0)
show("4 steps, cut at 1e-4", kicked_ising(4, 0.1), min_coeff=1e-4)
show("4 steps, cut at 1e-6", kicked_ising(4, 0.1), min_coeff=1e-6)
show("8 steps, cut at 1e-3", kicked_ising(8, 0.5), min_coeff=1e-3)
