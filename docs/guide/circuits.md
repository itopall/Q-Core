# Circuits, counts and seeds

## A first circuit

A `Circuit` has a fixed number of qubits and classical bits. Gate methods append one
operation each and check it at once: a qubit out of range raises `ValueError`.
`run(circuit, shots, seed=...)` samples the circuit and returns a `dict` from
bitstring to count. `statevector(circuit)` returns the final amplitudes of a circuit
without measurements as a NumPy array.

<!-- example: bindings/python/examples/first_circuit.py -->
```python
"""Build a Bell circuit, sample it, and look at its state."""

import qcore

bell = qcore.Circuit(2, 2)  # 2 qubits, 2 classical bits
bell.h(0)
bell.cx(0, 1)
bell.measure_all()  # qubit i -> clbit i

counts = qcore.run(bell, 1000, seed=1)
print(dict(sorted(counts.items())))  # bitstrings: highest clbit first

# Without measurements, ask for the state itself.
pair = qcore.Circuit(2)
pair.h(0)
pair.cx(0, 1)
psi = qcore.statevector(pair)  # complex128 NumPy array, index = basis state
print([round(float(abs(a)) ** 2, 3) for a in psi])

# Qubit q is bit q of the index: X on qubit 0 alone gives index 1, bitstring "01".
flip = qcore.Circuit(2, 2)
flip.x(0)
flip.measure_all()
print(qcore.run(flip, 5, seed=1))
```

<!-- output: bindings/python/examples/first_circuit.py -->
```text
{'00': 493, '11': 507}
[0.5, 0.0, 0.0, 0.5]
{'01': 5}
```

Two conventions, both Qiskit's:

- **Qubit `q` is bit `q` of a basis-state index** (little-endian): amplitude `psi[i]`
  belongs to the state where qubit `q` is `(i >> q) & 1`.
- **Bitstrings put the highest classical bit first**: in `"01"`, clbit 0 is the
  rightmost character. `measure_all()` measures qubit `i` into clbit `i`;
  `measure(qubit, clbit)` picks the bit.

The gate set: `x y z h s sdg t tdg`, rotations `rx ry rz` and phase `p`, two-qubit
`cx cz swap rzz cp`, multi-controlled `mcz`, and the non-unitary `measure`, `reset`
and `delay` (see [Noise](noise.md#idle-noise)). Gate matrices and angle conventions
are Qiskit's: `rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})`. More gates (`u`, `ccx`, `cswap`,
controlled and inverted gates, …) are available through
[OpenQASM 3 import](qasm.md), which lowers them to this set.

## Seeds and reproducibility

All randomness comes from one seeded generator: the same circuit, shots, seed and
options give the same counts on every machine and thread count, for a given Q-Core
version. `seed` defaults to 0, so leaving it out is reproducible too; vary it to get
independent samples.

<!-- example: bindings/python/examples/reproducibility.py -->
```python
"""Seeds make every run repeatable."""

import qcore

c = qcore.Circuit(3, 3)
for q in range(3):
    c.h(q)
c.measure_all()

a = qcore.run(c, 100, seed=42)
b = qcore.run(c, 100, seed=42)
other = qcore.run(c, 100, seed=43)
print("same seed, same counts:", a == b)
print("other seed, same counts:", a == other)
print("total shots:", sum(a.values()))
```

<!-- output: bindings/python/examples/reproducibility.py -->
```text
same seed, same counts: True
other seed, same counts: False
total shots: 100
```

A later Q-Core version may change the counts for a seed; the
[changelog](../../CHANGELOG.md) says when.

## Every shot's bits

Counts lose the shot order and put the highest clbit first. A decoder or any
per-shot post-processing wants each shot's register as it is: `run(..., memory=True)`
returns `(counts, bits)`, where `bits` is a `(shots, num_clbits)` `uint8` array whose
row `s` is shot `s` in the order it was drawn and whose column `i` is clbit `i`. The
counts are the histogram of those rows, the same as without `memory`. It works with
every `method`, `"auto"` included.

<!-- example: bindings/python/examples/shot_memory.py -->
```python
"""Every shot's bits, in clbit order, with run(..., memory=True)."""

import qcore

c = qcore.Circuit(3, 3)
c.h(0)
c.cx(0, 1)
c.x(2)
c.measure_all()

counts, bits = qcore.run(c, 6, seed=1, memory=True)
print(bits.shape, bits.dtype)  # (shots, clbits)
print(bits)  # row s = shot s; column i = clbit i (not reversed)
print("parity of clbits 0 and 1 per shot:", bits[:, 0] ^ bits[:, 1])
print("same counts as without memory:", counts == qcore.run(c, 6, seed=1))
```

<!-- output: bindings/python/examples/shot_memory.py -->
```text
(6, 3) uint8
[[1 1 1]
 [1 1 1]
 [1 1 1]
 [0 0 1]
 [1 1 1]
 [0 0 1]]
parity of clbits 0 and 1 per shot: [0 0 0 0 0 0]
same counts as without memory: True
```

## Conditions on measured bits

`c.if_else(condition, then_body, else_body=None)` runs a body only when measured bits
hold a value, as Qiskit's `if_test`: `condition` is `(clbit, True)` (or `False`, 0, 1)
or `([clbits], value)` with bit `k` of `value` compared with `clbits[k]`. A body is a
circuit with the same qubit and clbit counts; it may measure and hold further blocks,
and a clbit never measured reads 0. Every `method` runs such circuits, `to_qasm3` and
`from_qasm3` read and write them as `if (…) { … } else { … }`, and
`outcome_average(circuit, noise=None)` gives their exact output without sampling: the
density matrix averaged over every outcome and each final register's probability.

<!-- example: bindings/python/examples/feed_forward.py -->
```python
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
```

<!-- output: bindings/python/examples/feed_forward.py -->
```text
{'000': 277, '001': 227, '010': 247, '011': 249}
{'000': 0.25, '001': 0.25, '010': 0.25, '011': 0.25}
['if (c[1]) {', 'if (c[0]) {']
```

## Classical variables and expressions

`c.var(name, ty, init=0)` declares a variable of type `"bool"`, `"uint[n]"` (n from 1
to 64) or `"float"` and returns a `Var`. It holds `init` when every run, and every `Session.apply`,
starts (unless the session [shares](sessions.md#keeping-a-score-classical-state-across-calls) it), and it is not
part of the counts or the memory: it exists to steer the circuit.
`c.store(target, value)` writes an expression to a `Var`, to one clbit (a `bool`) or to a
list of clbits (a `uint`'s low bits), and `if_else`, `while_loop` and `switch` take an
expression where they took a condition or clbits.

Expressions come from Python operators on a `Var` or another `Expr` (`n + 1`, `a & b`,
`~a`, `a << 1`, `n < 3`, `n == 3`, `//` for division) or from the Qiskit-named
constructors in `qcore.expr` (`expr.add`, `expr.logic_and`, `expr.equal`, `expr.cast`, …).
An `int` is a literal, `expr.clbit(i)` reads a clbit and `expr.register([i, j])` a
register. Types follow Qiskit's (a bit operator takes two `bool`s or two `uint`s, a
comparison gives a `bool`, a store needs no cast) and are checked when the expression
reaches the circuit, which raises `ValueError`. `uint` arithmetic wraps modulo 2^n,
shifts are logical, division rounds toward zero and a zero divisor raises `ValueError`
when the run reaches it. Every comparison builds an expression, so an `Expr` has no truth
value: write `expr.logic_and(a, b)` where Python would use `and`. A body that reads or
stores a variable is built with `c.body()`, which shares the circuit's variables (pass
`loop_body=True` for `break_loop` and `continue_loop`).

<!-- example: bindings/python/examples/classical_variables.py -->
```python
"""Classical variables: retry a measurement at most three times and record giving up."""

import qcore
from qcore import expr

c = qcore.Circuit(1, 2)  # clbit 0: the last outcome; clbit 1: gave up
tries = c.var("tries", "uint[2]")  # starts at 0 on every run; not part of the counts

attempt = c.body()  # a body that shares the circuit's variables
attempt.reset(0)
attempt.ry(1.3, 0)
attempt.measure(0, 0)
attempt.store(tries, tries + 1)
# Retry while fewer than three attempts were made and the last one read 0.
c.while_loop(expr.logic_and(tries < 3, expr.logic_not(expr.clbit(0))), attempt)
c.store(1, expr.logic_and(tries == 3, expr.logic_not(expr.clbit(0))))  # three failures

print(qcore.run(c, 1000, seed=3))  # keys: gave up, then the last outcome
_, probabilities, _ = qcore.outcome_average(c)  # exact, no sampling
print({k: round(p, 6) for k, p in probabilities.items()})
print([line for line in c.to_qasm3().splitlines() if "tries" in line])  # OpenQASM 3
```

<!-- output: bindings/python/examples/classical_variables.py -->
```text
{'01': 732, '10': 268}
{'01': 0.745462, '10': 0.254538}
['uint[2] tries;', 'tries = 0;', 'while (tries < 3 && !c[0]) {', '  tries = tries + 1;', 'c[1] = tries == 3 && !c[0];']
```

`to_qasm3` writes variables, stores and expressions as Qiskit's `qasm3.dumps` does and
`from_qasm3` reads them back, so a Qiskit circuit built with `add_var` and `store` runs
here. Text with several bit registers that reads one of them whole is written back
with one register per piece (`bit[3] c0; bit[1] c1;`), since a circuit keeps no
register names.

### Floats, single bits and loop angles

`c.var(name, "float", init)` declares a 64-bit IEEE float (`float[64]` in OpenQASM 3),
and a Python `float` in an expression is a float literal. Floats take `+`, `-`, `*`,
`/`, comparisons and unary minus (`-x`, also `expr.negate`); a float and a `uint` do not
mix without `expr.cast`, which truncates a float toward zero and fails the run when the
value does not fit. `u[k]` (or `expr.index(u, k)`) reads bit `k` of a `uint` as a `bool`,
and `c.store(v[k], value)` writes one bit of a variable `v`.

A gate in a `for_loop` body reads the loop's value through `qcore.LoopVar()`, built like
a `Param`: `0.1 + 0.2 * qcore.LoopVar()` is the angle `0.1 + 0.2·i` in the iteration
where the loop holds `i`. `qcore.LoopVar(1)` reads the loop one level further out.
Each iteration binds the angle when the gate runs, so the loop gives what the unrolled
circuit gives; the stabilizer backend refuses loop angles, as it refuses any angle it
cannot check is Clifford.

<!-- example: bindings/python/examples/loop_angles.py -->
```python
"""Loop angles, float variables and single bits of a uint."""

import qcore

c = qcore.Circuit(1, 2)  # clbit 0: the qubit; clbit 1: a flag computed from variables
# Each iteration rotates by 0.1 + 0.2 * i, where i is the loop's value: 0, 1, 2, 3.
body = c.body(loop_body=True)
body.ry(0.1 + 0.2 * qcore.LoopVar(), 0)
c.for_loop(range(4), body)
c.measure(0, 0)

total = c.var("total", "float", 0.1 * 4 + 0.2 * (0 + 1 + 2 + 3))  # the summed angle
flags = c.var("flags", "uint[4]")
c.store(flags[2], -total < -1.5)  # set bit 2 of flags: the sum exceeds 1.5
c.store(1, flags[2])

print(qcore.run(c, 1000, seed=5))  # keys: flag, then the qubit
_, probabilities, _ = qcore.outcome_average(c)  # exact: sin(1.6 / 2) ** 2 for "1"
print({k: round(p, 6) for k, p in probabilities.items()})
print(c.to_qasm3().splitlines()[3:])  # OpenQASM 3
```

<!-- output: bindings/python/examples/loop_angles.py -->
```text
{'10': 474, '11': 526}
{'10': 0.4854, '11': 0.5146}
['qubit[1] q;', 'float[64] total;', 'uint[4] flags;', 'total = 1.6;', 'flags = 0;', 'for int _loop_i_0 in [0:3] {', '  ry(0.1 + 0.2*_loop_i_0) q[0];', '}', 'c[0] = measure q[0];', 'flags[2] = -total < -1.5;', 'c[1] = flags[2];']
```

## Parameters

A `Param(i)` stands for `values[i]` until `bind(values)` returns a concrete copy, so
an ansatz is built once and bound per evaluation. Parameters scale (`0.5 * Param(1)`,
`-Param(0)`); every rotation, `p`, `rzz` and `cp` takes them. Running or simulating a
circuit with unbound parameters raises `ValueError`.

<!-- example: bindings/python/examples/parameters.py -->
```python
"""Parametric circuits: build once, bind many times."""

import math

import qcore

theta = qcore.Param(0)  # the angle values[0] once bound
c = qcore.Circuit(1)
c.ry(theta, 0)
c.rz(-0.5 * qcore.Param(1), 0)  # a scaled parameter: -0.5 * values[1]
print("parameters:", c.num_params)

for value in (0.0, math.pi / 2, math.pi):
    bound = c.bind([value, 0.3])
    p1 = qcore.expectation(bound, [("I", 0.5), ("Z", -0.5)])  # P(1) = (1 - <Z>) / 2
    print(f"theta = {value:.4f}: P(1) = {p1:.4f}")
```

<!-- output: bindings/python/examples/parameters.py -->
```text
parameters: 2
theta = 0.0000: P(1) = 0.0000
theta = 1.5708: P(1) = 0.5000
theta = 3.1416: P(1) = 1.0000
```

Next: [choosing a backend](backends.md).
