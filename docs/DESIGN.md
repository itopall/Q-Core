# Q-Core design

## Goal

One quantum core for every use: algorithms, physics/noise simulation and games.
The IR is the contract (the core's "ISA"); everything else is a layer or plugin.
First consumer: **algorithms**, because their results are mathematically checkable.

## Fixed decisions

1. **Language:** Rust (Cargo workspace). Python bindings via PyO3 come in M2.
2. **Qubit ordering:** little-endian, same as Qiskit (qubit 0 is the least
   significant bit of the basis-state index). Required for Aer cross-checks and
   QIT integration; changing it later is expensive.
3. **Backends declare capabilities** (max qubits, gate set, noise support) so the
   runtime can pick one. Planned: StateVector → Stabilizer → DensityMatrix → MPS.
4. **Determinism:** every random choice goes through a seeded RNG; the same
   seed gives the same counts. Q-Core ships its own xoshiro256** generator
   (`qcore_sim::SeededRng`) instead of `rand_chacha`, so a seed's output can
   never change with a third-party crate upgrade.
5. **Two execution modes:** batch (`run(circuit, shots, seed)`) now; an
   interactive session API (`apply`, `measure`, `peek`) later, for games.
6. **Correctness before speed:** state as `Vec<Complex64>`, gates applied via bit
   masks; parallelism (`rayon`) only after M1.

## Milestones

| Stage | Scope | Done when | Status |
|---|---|---|---|
| M0 | IR, StateVector, 1- and 2-qubit gates, measure, seed | Bell/GHZ amplitudes match analytic values; norm preserved (property tests) | Done — #1, PR #2 |
| M1 | Algorithms: DJ, BV, QFT, Grover | State vectors match Qiskit Aer fixtures within 1e-10 | Done — #3, PR #4 |
| M2 | Parametric gates, Pauli expectation values, PyO3 bindings | A small QAOA circuit runs from Python and matches Aer | Next |
| M3 | OpenQASM 3 subset parser, benchmark vs Aer | Circuits exported from Qiskit run on Q-Core | — |
| Later | Session API, Stabilizer backend, noise models | — | — |

Known follow-ups: no CI yet; every shot re-simulates the whole circuit
(sampling once for terminal-only measurements would make large shot counts cheap).

## Non-goals (for now)

- Real hardware access.
- Claims of performance or quantum advantage.
