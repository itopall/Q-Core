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
6. **Correctness before speed, then measured speed:** state as `Vec<Complex64>`.
   Kernels (`qcore-sim/src/kernels.rs`) work on aligned block pairs of the op's
   highest qubit, which keeps loops branch-free and lets `rayon` split work
   without `unsafe`. `SimOptions` controls single-qubit gate fusion (default on)
   and parallel kernels (default from 16 qubits, the measured crossover). Every amplitude gets the same
   arithmetic on any thread count, and reductions (probabilities, expectation
   values) stay sequential, so results never depend on the number of threads.
   Fusion changes results only by floating-point rounding; a seed therefore
   reproduces counts exactly for a given Q-Core version and `SimOptions`.
   `tests/kernel_equivalence.rs` checks all modes against a naive reference.
7. **Parameters are indices with a coefficient:** an angle is a number or
   `coeff × params[index]`. A circuit is a reusable template; `bind` returns a
   numeric copy, and simulating an unbound circuit is an error. Names are left to
   frontends.
8. **Observables are real-weighted Pauli sums** with Qiskit label order (rightmost
   character is qubit 0); expectation values are exact on the state vector.
9. **Python bindings live outside the Cargo workspace** (`bindings/python`, built
   with maturin) so `cargo test --workspace` never links libpython. Observables
   cross the boundary as `(label, coeff)` lists.
10. **OpenQASM 3 is the interchange format,** limited to what `qiskit.qasm3.dumps`
    emits for Q-Core's gate set (`qcore-qasm`). Registers are flattened in
    declaration order; anything outside the subset fails with a line and column
    rather than being approximated. Global phase is not carried.

## Milestones

| Stage | Scope | Done when | Status |
|---|---|---|---|
| M0 | IR, StateVector, 1- and 2-qubit gates, measure, seed | Bell/GHZ amplitudes match analytic values; norm preserved (property tests) | Done — #1, PR #2 |
| M1 | Algorithms: DJ, BV, QFT, Grover | State vectors match Qiskit Aer fixtures within 1e-10 | Done — #3, PR #4 |
| M2 | Parametric gates, Pauli expectation values, PyO3 bindings | A small QAOA circuit runs from Python and matches Aer | Done — #7, PR #8 |
| M3 | OpenQASM 3 subset parser, benchmark vs Aer | Circuits exported from Qiskit run on Q-Core | Done — #9 |
| Later | Session API, Stabilizer backend, noise models | — | — |

Known follow-ups: every shot re-simulates the whole circuit
(sampling once for terminal-only measurements would make large shot counts cheap);
expectation values are exact only — no shot-based estimator yet; the Python
module returns plain lists (no NumPy arrays) and has no type stubs; the QASM
subset has no parameters (`input`), custom `gate` definitions or `ctrl @`
modifiers, so multi-controlled phases on 3+ qubits (e.g. Grover's MCZ) cannot be
exported; the kernels have no SIMD-specific code, no multi-gate fusion and no
cache blocking across gates (timings in `docs/benchmarks/`).

## Non-goals (for now)

- Real hardware access.
- Claims of performance or quantum advantage.
