# Limitations

Q-Core is a **classical simulator**: it offers no quantum speed-up and no access to
real hardware. The full, current list of known gaps is "Known follow-ups" in
[docs/DESIGN.md](../DESIGN.md); the ones a user meets first:

- **Size.** The state vector needs 16 · 2^n bytes (24 qubits by default, 30 at
  most); the density matrix 16 · 4^n bytes (12 qubits in `run`, 14 at most). Larger
  circuits need the stabilizer (Clifford only) or MPS (low entanglement), or, for
  expectation values alone, [Pauli
  propagation](expectation.md#more-than-100-qubits-pauli-propagation), whose values are
  approximate and whose error is not always known.
- **Gate set.** The IR has the gates listed in [Circuits](circuits.md#a-first-circuit);
  others arrive through OpenQASM and are lowered to them.
- **OpenQASM.** A subset: control flow and `bool` / `uint[n]` / `float[64]` variables,
  but no angle variables, `duration`/`stretch` values or non-integer powers
  ([details](qasm.md#the-supported-subset)).
- **Noise.** No idle errors without explicit `delay` or `id` ops (no gate durations or
  scheduling), no Kraus channels on three or more qubits, no correlated readout
  errors; the stabilizer takes Pauli and readout errors only.
- **Estimator.** Equal shots per group and greedy qubit-wise grouping (no allocation
  by variance, no general commuting groups).
- **`method="auto"`** uses thresholds measured on one CPU; it never picks the
  density matrix, and `Session` and `estimate` take explicit methods only.
- **Distribution.** Wheels for x86_64 Linux only; nothing on PyPI or crates.io (see
  [Install](install.md)).
