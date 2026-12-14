"""Export to OpenQASM 3 and parse it back."""

import numpy as np
import qcore

c = qcore.Circuit(2, 2)
c.h(0)
c.cp(0.25, 0, 1)
c.measure_all()

text = c.to_qasm3()
print(text)

source = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
gate maj a, b, cin { cx cin, b; cx cin, a; ccx a, b, cin; }
x q[0];
maj q[0], q[1], q[2];
c = measure q;
"""
parsed = qcore.from_qasm3(source)
print(parsed.num_qubits, "qubits,", len(parsed), "ops")
print(qcore.run(parsed, 10, seed=1))

# A parametric circuit keeps its parameters as `input float[64]` declarations.
ansatz = qcore.Circuit(2)
ansatz.ry(qcore.Param(0), 0)
ansatz.cx(0, 1)
again = qcore.from_qasm3(ansatz.to_qasm3())
same = np.allclose(qcore.statevector(again.bind([0.7])), qcore.statevector(ansatz.bind([0.7])))
print("round trip keeps the state:", same)

try:
    qcore.from_qasm3('OPENQASM 3.0;\nqubit q;\nfloat[64] theta = 0.5;\nrx(theta) q;\n')
except ValueError as err:
    print("ValueError:", err)  # floating-point variables are outside the subset
