"""Conditions on measured bits: teleportation with if_else, run and averaged exactly."""

import qcore

c = qcore.Circuit(3, 3)
c.ry(1.1, 0)  # the state to send, on qubit 0
c.h(1)
c.cx(1, 2)
c.cx(0, 1)
c.h(0)
c.measure(0, 0)
c.measure(1, 1)

fix_x = qcore.Circuit(3, 3)  # a body has the circuit's qubit and clbit counts
fix_x.x(2)
fix_z = qcore.Circuit(3, 3)
fix_z.z(2)
c.if_else((1, True), fix_x)  # X on qubit 2 when clbit 1 is 1
c.if_else((0, True), fix_z)  # Z on qubit 2 when clbit 0 is 1

c.ry(-1.1, 2)  # undo the preparation on qubit 2: it must read 0
c.measure(2, 2)

print(qcore.run(c, 1000, seed=7))  # clbit 2 (first character) is always 0
rho, probabilities, _ = qcore.outcome_average(c)  # exact, no sampling
print({k: round(p, 12) for k, p in probabilities.items()})
print([line for line in c.to_qasm3().splitlines() if line.startswith("if")])  # OpenQASM 3
