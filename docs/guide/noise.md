# Noise

A `NoiseModel` adds errors after gates and to readout. `run`, `estimate` and
`Session` take it as `noise=`. The state vector, stabilizer and MPS backends sample
it with quantum trajectories (each shot draws its own errors from the seeded
stream); the density matrix applies it exactly.

## Gate and readout errors

Without `gates` or `qubits`, an error follows every gate of its size: one-qubit
errors every one-qubit gate, two-qubit errors every two-qubit gate.

<!-- example: bindings/python/examples/noise_basics.py -->
```python
"""Depolarizing gate errors and readout errors, sampled with quantum trajectories."""

import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)  # after every one-qubit gate
noise.add_depolarizing(0.03, num_qubits=2)  # after every two-qubit gate
noise.add_readout(0.02, 0.05)  # P(read 1 | 0), P(read 0 | 1) on every qubit

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()

ideal = qcore.run(bell, 10_000, seed=1)
noisy = qcore.run(bell, 10_000, seed=1, noise=noise)
print("ideal:", dict(sorted(ideal.items())))
print("noisy:", dict(sorted(noisy.items())))
print("same seed, same noisy counts:", noisy == qcore.run(bell, 10_000, seed=1, noise=noise))
```

<!-- output: bindings/python/examples/noise_basics.py -->
```text
ideal: {'00': 4993, '11': 5007}
noisy: {'00': 4771, '01': 415, '10': 414, '11': 4400}
same seed, same noisy counts: True
```

The error types:

| Method | Error |
|---|---|
| `add_depolarizing(p, num_qubits=1)` | depolarizing channel on 1 or 2 qubits |
| `add_pauli([(label, p), ...])` | a Pauli channel (labels of up to 8 qubits) |
| `add_amplitude_damping(gamma)`, `add_phase_damping(lam)` | one-qubit damping |
| `add_thermal_relaxation(t1, t2, time, excited_state_population=0.0)` | T1/T2 relaxation over a gate time |
| `add_kraus(ops)` | any channel: 2×2 operators for one qubit, 4×4 for two |
| `add_readout(p1_given_0, p0_given_1)` | flips the reported bit, not the state |
| `add_delay_relaxation(t1, t2)` | relaxation over each `delay` (see below) |

The stabilizer backend takes Pauli and readout errors only; a Kraus-type error
(damping, relaxation, `add_kraus`) there raises `ValueError`.

## Rules: which gates and qubits

Every gate-error method takes `gates` and `qubits`, with Qiskit Aer's meaning
(`add_all_qubit_quantum_error` / `add_quantum_error`):

- `gates=[...]` names the ops the error follows: Aer's gate names (`"h"`, `"cx"`,
  `"rx"`, `"mcphase"` for `mcz`, …; `"id"` for `Circuit.id`) plus `"measure"`, `"reset"` and `"delay"`. An
  error on `measure` acts just before the measurement.
- `qubits=[...]` limits it to exactly those qubits; there it **replaces** the errors
  given without `qubits`.
- Errors on the same op **compose in call order**.
- A `delay` takes errors only when one names it.

<!-- example: bindings/python/examples/noise_rules.py -->
```python
"""Errors on named gates and qubits, Kraus channels, and errors on measure, reset and delay."""

import numpy as np
import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)  # every one-qubit gate, every qubit
noise.add_depolarizing(0.05, gates=["h"], qubits=[0])  # h on qubit 0: replaces the above there
noise.add_thermal_relaxation(50.0, 30.0, 0.1, gates=["rx", "ry"])  # T1, T2, gate time (any one unit)
k0 = np.eye(4, dtype=complex)
k0[3, 3] = np.sqrt(0.9)
k1 = np.zeros((4, 4), dtype=complex)
k1[0, 3] = np.sqrt(0.1)  # |11> -> |00>, index x0 + 2*x1 as in Qiskit
noise.add_kraus([k0, k1], gates=["cx"])
noise.add_pauli([("X", 0.02)], gates=["reset"])  # a bad reset, sometimes left in |1>
noise.add_thermal_relaxation(50.0, 30.0, 1.0, gates=["measure"])  # acts before measuring
noise.add_readout(0.1, 0.1, qubits=[1])  # qubit 1's readout only

# Idle noise: relaxation over every delay's duration (T1, T2 in seconds).
noise.add_delay_relaxation(50e-6, 30e-6)

c = qcore.Circuit(2, 2)
c.x(0)
c.delay(20.0, 0, unit="us")  # qubit 0 waits 20 microseconds in |1>
c.measure(0, 0)
c.reset(1)
c.measure(1, 1)
counts = qcore.run(c, 10_000, seed=5, noise=noise)
print(dict(sorted(counts.items())))
print(f"P(qubit 0 decayed) ~ {sum(k for b, k in counts.items() if b[-1] == '0') / 10_000:.3f}")
```

<!-- output: bindings/python/examples/noise_rules.py -->
```text
{'00': 3055, '01': 5746, '10': 413, '11': 786}
P(qubit 0 decayed) ~ 0.347
```

Two-qubit Kraus operators use Qiskit's index order, `x0 + 2*x1` with `x0` the gate's
first qubit, as `qiskit_aer.noise.kraus_error`.

## Idle noise

`Circuit.id(q)` is the identity on qubit `q` and the simplest idle hook: it changes no
state on any backend, and an error rule naming `"id"` (`gates=["id"]`) strikes it, as
in Aer. Put one on every idle qubit where a step of noise should act.

`Circuit.delay(duration, q, unit="dt")` makes qubit `q` wait (`unit` is `"dt"`,
`"ns"`, `"us"`, `"ms"` or `"s"`). Without errors it is the identity on every backend.
`add_delay_relaxation(t1, t2)` adds thermal relaxation over each delay's duration,
with `t1` and `t2` in seconds, as Aer's `RelaxationNoisePass`; `set_dt(seconds)`
converts delays given in `dt`. Q-Core inserts no idle time by itself: gate durations
and scheduling are not modelled, so idle noise exists only where the circuit has an
explicit `delay` — as in Aer.

## Exact noisy results: density matrix

`method="density_matrix"` applies every gate error as a channel to ρ, so results have
no trajectory noise. It needs 16 · 4^n bytes: up to 12 qubits in `run`, 14 in
`density_matrix()` and `Session`. It is the reference the trajectory methods are
checked against; `method="auto"` never picks it.

<!-- example: bindings/python/examples/density_matrix.py -->
```python
"""Exact noisy results with the density-matrix method."""

import numpy as np
import qcore

noise = qcore.NoiseModel()
noise.add_depolarizing(0.01)
noise.add_depolarizing(0.03, num_qubits=2)

pair = qcore.Circuit(2)
pair.h(0)
pair.cx(0, 1)

rho = qcore.density_matrix(pair, noise=noise)  # (4, 4) complex128, no sampling error
print("shape:", rho.shape)
print("diagonal:", np.round(rho.diagonal().real, 4).tolist())
print(f"purity Tr(rho^2): {np.trace(rho @ rho).real:.4f}")

s = qcore.Session(2, seed=7, noise=noise, method="density_matrix")
s.apply(pair)
print(f"<ZZ> = {s.expectation([('ZZ', 1.0)]):.4f}")  # exact Tr(rho ZZ)

bell = qcore.Circuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure_all()
counts = qcore.run(bell, 10_000, seed=1, noise=noise, method="density_matrix")
print(dict(sorted(counts.items())))
```

<!-- output: bindings/python/examples/density_matrix.py -->
```text
shape: (4, 4)
diagonal: [0.4925, 0.0075, 0.0075, 0.4925]
purity Tr(rho^2): 0.9463
<ZZ> = 0.9700
{'00': 4930, '01': 63, '10': 93, '11': 4914}
```

## Parity with Qiskit Aer

Noise models follow Aer's semantics call by call; the test suite replays each model
on Aer and checks every backend against it (within 5σ for sampled counts, 1e-10 for
the density matrix). The parity record is [docs/noise-parity.md](../noise-parity.md).
Not supported: Kraus channels on three or more qubits and correlated readout errors.

Next: [interactive sessions](sessions.md).
