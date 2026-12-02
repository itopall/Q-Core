# qcore-sim

Python bindings for [Q-Core](https://github.com/itopall/Q-Core), a quantum circuit
simulator written in Rust: state-vector, stabilizer and matrix-product-state
backends, seeded sampling, noise models, interactive sessions, expectation values
of Pauli observables and an OpenQASM 3 subset. Q-Core is a classical simulator; it
claims no quantum advantage.

The distribution is called `qcore-sim`; the module is imported as `qcore`.

```bash
pip install qcore-sim
```

Wheels are built for CPython on x86_64 Linux. On other platforms pip builds from
the source distribution, which needs a Rust toolchain.

```python
import numpy as np
import qcore

c = qcore.Circuit(3)
c.h(0)
c.cx(0, 2)
psi = qcore.statevector(c)        # np.ndarray, complex128, shape (8,)
print(np.abs(psi) ** 2)           # ≈ [0.5, 0, 0, 0, 0, 0.5, 0, 0]

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
ansatz = qcore.qaoa_maxcut(4, edges, reps=1)      # parameters: [γ0, β0]
cut = qcore.maxcut_observable(4, edges)           # [(label, coeff), ...]
print(qcore.expectation(ansatz.bind([0.6, 0.35]), cut))
```

Qubit `q` is bit `q` of a basis-state index and gate conventions follow Qiskit.
Type stubs and a `py.typed` marker ship with the package. The same seed gives the
same counts for a given version and set of options.

Documentation, the changelog and the issue tracker live in the
[repository](https://github.com/itopall/Q-Core). Licensed under either of
MIT or Apache-2.0, at your option.
