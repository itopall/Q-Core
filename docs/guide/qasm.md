# OpenQASM 3 and Qiskit

`Circuit.to_qasm3()` writes OpenQASM 3 with `stdgates.inc` names and registers `q`
and `c`; `from_qasm3(text)` parses it back. Parameters become `input float[64]`
declarations.

<!-- example: bindings/python/examples/qasm_roundtrip.py -->
```python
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
    qcore.from_qasm3('OPENQASM 3.0;\nqubit q;\nangle[20] theta = 0.5;\nrx(theta) q;\n')
except ValueError as err:
    print("ValueError:", err)  # angle variables are outside the subset
```

<!-- output: bindings/python/examples/qasm_roundtrip.py -->
```text
OPENQASM 3.0;
include "stdgates.inc";
bit[2] c;
qubit[2] q;
h q[0];
cp(0.25) q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];

3 qubits, 9 ops
{'001': 10}
round trip keeps the state: True
ValueError: line 3, column 1: OpenQASM feature `angle` is not supported by Q-Core
```

## The supported subset

The parser reads what `qiskit.qasm3.dumps` emits:

- `qubit`/`bit` and `qreg`/`creg` declarations, physical qubits `$k`, register
  broadcast, both `measure` forms, `reset`, `barrier`;
- the gates of `stdgates.inc` (`id x y z h s sdg t tdg sx rx ry rz p u1 u2 u3 cx cy
  cz ch cp crx cry crz cu ccx swap cswap`, plus `phase`, `cphase`, `CX`) and `U`;
- angle expressions over numbers, `pi`, `tau`, `euler`, `+ - * /` and parentheses;
  parameters (`input float[64] name;`) in affine expressions such as `2*theta - pi/4`;
- `gate` definitions (inlined), `ctrl @`, `negctrl @`, `inv @` and `pow(k) @` for a
  constant integer `k`;
- `delay[<number><unit>]` with a literal duration;
- `if (condition) … else …` with bodies of the statements above (nested `if`
  included); a condition is a bit (`c[0]`, `!c[0]`, `c[0] == 1`), a register compared
  with an integer (`c == 5`, bit `k` of the integer is `c[k]`), or such terms joined
  by `&&`;
- `while (condition) …`, `for int _ in [a:b] …` and `[a:step:b]` (the end inclusive,
  as Qiskit writes `range`), `break;` and `continue;`, and `switch` in the form Qiskit
  writes (`int x;` declared, then `x = c;` right before `switch (x) { case 1, 2 { … }
  default { … } }`). A `for` body uses its loop variable only in gate angles
  (`ry(0.1 + 0.3*i)`; a sum of terms is one gate per term), and a `while` that
  runs more than `max_while_iterations` times (2^20 by default) in one entry fails the
  run. `to_qasm3` writes them back in the same form (a `switch` must read the whole
  register or one clbit);
- classical variables: `bool b;`, `uint[n] u;` and `float[64] x;` (with `= value`, or
  Qiskit's `u = 3;` right after the declarations), assignments to a variable, a clbit,
  a register or one bit `u[k]`, and
  expressions with OpenQASM's precedence (`! ~ * / + - << >> < <= > >= == != & ^ | && ||`,
  parentheses, unary `-` on a float, `bool(e)`, `uint[n](e)` and `float[64](e)`) over
  clbits, registers, variables, bits `u[k]`, integer and float literals, as `if` /
  `while` conditions and `switch` values. `to_qasm3` writes them
  the same way; a register read other than the whole `c` (from text with several
  registers) is written as one of consecutive registers `c0`, `c1`, … split at the ends
  of every register read.

Gates outside Q-Core's own set are lowered to it, so `to_qasm3` and noise models see
the lowered ops (a `ccx` becomes phases and one-qubit gates). Everything else —
angle variables, `input` variables other than `float[64]`,
`duration`/`stretch` values, non-integer powers — is rejected with a line and column, as
the example shows.

## From Qiskit to Q-Core

Transpile to a basis Q-Core runs directly (this avoids lowering), export with
`qiskit.qasm3.dumps` and parse. OpenQASM 3 carries no global phase, so states agree
up to one:

<!-- example: bindings/python/examples/qiskit_interop.py -->
```python
"""Run a Qiskit circuit on Q-Core and compare with Qiskit's own state vector.

Needs `qiskit` (`pip install qiskit`); Q-Core itself does not depend on it.
"""

import numpy as np
import qcore
from qiskit import qasm3, transpile
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

basis = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
         "rx", "ry", "rz", "p", "cx", "cz", "swap", "cp"]  # fmt: skip
qc = transpile(random_circuit(5, 10, seed=1), basis_gates=basis, seed_transpiler=1)
circuit = qcore.from_qasm3(qasm3.dumps(qc))
ours = qcore.statevector(circuit)
theirs = Statevector(qc).data  # same little-endian qubit order
# OpenQASM 3 has no global phase, so compare the states up to one.
fidelity = abs(np.vdot(theirs, ours)) ** 2
print(circuit.num_qubits, f"qubits, fidelity with Qiskit: {fidelity:.6f}")
```

<!-- output: bindings/python/examples/qiskit_interop.py -->
```text
5 qubits, fidelity with Qiskit: 1.000000
```

Qiskit 2.6 mis-exports an `mcphase` whose angle is a parameter expression; bind the
parameters before exporting such circuits.

Next: [games in Godot](godot.md).
