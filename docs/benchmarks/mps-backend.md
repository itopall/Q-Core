# MPS backend: implementation and measurements

Issue #51 implements the design in `mps-backend-model.md` (#44).

## What was built

- **`qcore_sim::linalg`.** Householder QR and a one-sided Jacobi SVD for complex
  matrices.
  - Both are sequential, use plain `Complex64` arithmetic and visit elements in a
    fixed order.
  - The SVD reaches 1e-13 reconstruction error with orthonormal factors, and finds
    a singular value of 2e-9 to 1e-20 absolute.
  - Results are bitwise reproducible.
- **`qcore_sim::MpsState`.** A matrix-product state in mixed canonical form.
  - `apply_1q`; two-qubit gates on neighbours by contraction, gate and SVD; distant
    gates by swapping the second qubit next to the first and back.
  - Phases on 3+ qubits (`mcp`) are a bond-dimension-2 operator over the span of
    their qubits, followed by a QR sweep and an SVD compression sweep.
  - `measure` and `reset` at the orthogonality centre; `sample`;
    `expectation(&Observable)`; `expectation_label`, which also takes labels longer
    than 64 qubits; `amplitudes` (≤ 30 qubits); `bond_dimensions`; `report`.
- **Options and report.** `MpsOptions { max_bond, truncation_threshold,
  fail_on_truncation }` uses Aer's rule and defaults: threshold 1e-16, no cap.
  `TruncationReport { discarded_weight, fidelity_lower_bound, max_bond,
  truncations }` is updated at every cut.
- **`qcore_sim::MpsBackend`.**
  - Default limit 1024 qubits.
  - With terminal measurements and no gate errors, the gates run once and every
    shot is drawn sequentially from the canonical form. Otherwise each shot runs
    the circuit.
  - Noise covers Pauli and Kraus gate errors (trajectories) and readout errors.
    `NoiseModel::after` gives other backends the same per-op error sampling.
  - `run_shots_with_report` returns the worst report over the shots.
- **`qcore_rt::run_mps`.** Returns `(Counts, TruncationReport)`.
- **Errors.** `SimError::InvalidMpsOptions` and `SimError::TruncationRequired`.

## Tests

`crates/qcore-sim/tests/mps_equivalence.rs`, `crates/qcore-sim/src/linalg.rs`,
`crates/qcore-qasm/tests/mps_aer.rs`, `crates/qcore-rt` (`run_mps`):

- **Exact agreement.** On 120 random circuits (n = 1–9, every op form, including
  distant gates and `mcp` on 3+ qubits in random order), amplitudes agree with the
  state vector within 1e-12 when nothing is truncated. With the default threshold,
  30 more circuits agree within 1e-12 and discard less than 1e-14.
- **Expectation values.** Two-term observables and single labels agree with the
  state vector within 1e-12 at n = 2–8. On 120 qubits, 600 Pauli labels after
  Clifford circuits agree with `StabilizerState` exactly.
- **Aer's `matrix_product_state`.** `fixtures/aer/m7_mps.json` holds 56 Pauli
  expectation values on an Ising chain (40 qubits, 8 Trotter steps), a random
  brickwork (48 qubits, depth 6), a QAOA ring (32 qubits, p = 2, with the
  wrap-around edge) and a QFT block among distant controlled phases (24 qubits).
  All agree within 1e-10.
- **Sampling.**
  - Terminal sampling and `MpsState::sample` pass a χ² test against the state
    vector's probabilities (40 000 shots).
  - Partial and repeated measurements give exact marginals.
  - Mid-circuit measure, reset and `mcp` match the state-vector backend's
    distribution.
  - A 500-qubit GHZ state yields only all-0 and all-1 outcomes.
- **Truncation.**
  - A Bell pair under a bond cap of 1 discards exactly 1/2 and stays normalised.
  - `fail_on_truncation` returns `TruncationRequired`.
  - GHZ never truncates (χ = 2).
  - On 20 random circuits with a cap of 3, the true fidelity with the state vector
    is never below the reported bound.
- **Noise.** Amplitude damping, a bit flip and a two-qubit Pauli error after a
  distant `cx` give the analytic probabilities within 5σ.
- **Determinism.** Counts and amplitudes are identical on rayon pools of 1 and 4
  threads and on repeated runs.
- **Errors.** Too many qubits, unbound parameters, invalid options, size mismatches.

Mutation checks: each of the following deliberate bugs fails at least one test.

| mutation | failing tests |
|---|---|
| gate with swapped qubit roles not flipped | 8 (and the Aer fixture) |
| kept singular values not renormalised after truncation | 2 |
| sampling picks the wrong branch | 3 |
| Jacobi rotation with the wrong phase sign | 2 (`linalg` unit tests) |
| orthogonality centre recorded on the wrong site after a split | 5 |
| `mcp` operator drops its phase factor | 5 |

## Timings (`cargo run --release -p qcore-sim --example mps_bench`)

Machine: i7-13650HX (20 threads, 24 MiB L3), release build at the commit of this
change. Each cell is the median of 3 runs after a warm-up. The state vector uses its
default options (all cores); the MPS backend is sequential by design. *max χ* is the
largest bond dimension during the run. The bench prints two decimals; the GHZ rows
at n = 24 and 26 come from a run that printed one decimal and showed 0.0, so they
are given as < 0.05 ms.

The machine was nearly idle (load average 1–3) for every row except the last.
Another job pushed the load to about 60 while qft (1e-10) at n = 32 ran, so that
row is an upper bound.

| circuit | n | state vector (ms) | MPS (ms) | MPS / SV | max χ | MPS memory | discarded weight |
|---|---|---|---|---|---|---|---|
| ghz | 24 | 226.1 | < 0.05 | < 0.001× | 2 | 3 KiB | 0 |
| ghz | 26 | 910.5 | < 0.05 | < 0.001× | 2 | 3 KiB | 0 |
| ghz | 1000 | — (2^1004 B) | 0.3 | — | 2 | 125 KiB | 0 |
| brickwork-d8 | 20 | 23.6 | 10.6 | 0.451× | 16 | 107 KiB | 9.5e-34 |
| brickwork-d8 | 24 | 819.8 | 13.2 | 0.016× | 16 | 139 KiB | 1.0e-33 |
| brickwork-d8 | 26 | 4072.6 | 15.0 | 0.004× | 16 | 155 KiB | 1.2e-33 |
| brickwork-d8 | 64 | — (2^68 B) | 50.1 | — | 16 | 459 KiB | 2.0e-33 |
| brickwork-d8 | 128 | — (2^132 B) | 104.8 | — | 16 | 964 KiB | 1.1e-16 |
| ising-10 | 20 | 134.3 | 12.0 | 0.089× | 10 | 38 KiB | 3.4e-15 |
| ising-10 | 24 | 1347.7 | 15.4 | 0.011× | 10 | 48 KiB | 4.5e-15 |
| ising-10 | 26 | 7142.9 | 24.8 | 0.003× | 10 | 53 KiB | 5.0e-15 |
| ising-10 | 64 | — (2^68 B) | 49.7 | — | 10 | 149 KiB | 1.5e-14 |
| ising-10 | 128 | — (2^132 B) | 104.7 | — | 10 | 311 KiB | 3.1e-14 |
| qaoa-ring-p1 | 20 | 11.1 | 0.8 | 0.074× | 4 | 9 KiB | 1.6e-30 |
| qaoa-ring-p1 | 24 | 306.8 | 1.1 | 0.004× | 4 | 11 KiB | 1.8e-30 |
| qaoa-ring-p1 | 26 | 1371.9 | 1.1 | 0.001× | 4 | 12 KiB | 2.9e-30 |
| qaoa-ring-p1 | 64 | — (2^68 B) | 2.9 | — | 4 | 31 KiB | 3.7e-30 |
| qaoa-ring-p1 | 128 | — (2^132 B) | 6.4 | — | 4 | 63 KiB | 1.1e-29 |
| qft | 12 | 0.2 | 85.7 | 464.468× | 59 | 14 KiB | 5.8e-15 |
| qft | 16 | 2.4 | 2360.6 | 989.094× | 127 | 23 KiB | 1.7e-14 |
| qft (1e-10) | 16 | 2.2 | 477.0 | 219.007× | 61 | 13 KiB | 1.6e-8 |
| qft (1e-10) | 20 | 16.5 | 2528.2 | 152.824× | 72 | 19 KiB | 3.3e-8 |
| qft (1e-10) | 24 | 763.5 | 7249.3 | 9.495× | 81 | 23 KiB | 5.7e-8 |
| qft (1e-10) | 32 | — (64 GiB) | 34161.6 | — | 91 | 42 KiB | 1.0e-7 |

## Reading

- **Low-entanglement circuits.** These are the circuits the backend is for.
  - At n = 24–26 it runs 60–1250× faster than Q-Core's own state vector on all
    cores, and GHZ runs more than 10 000× faster.
  - At 64 and 128 qubits it takes 3–105 ms in under 1 MiB.
  - Bond dimensions match the prototype (`mps-backend-model.md`): 2 for GHZ, 4 for
    the QAOA ring, 10 for Ising (the prototype found 9 on its transpiled version
    of the circuit), 16 for brickwork-d8.
  - Against the model's estimate at n = 128, measured times are 1.2–2.1× above its
    upper end: brickwork-d8 105 ms (model 45–90), Ising 105 ms (30–60), QAOA ring
    6.4 ms (1.5–3). They are in the range of Aer's MPS on one thread (55, 131 and
    14 ms).
- **QFT.** The model predicted this: exact QFT is 460–990× slower than the state
  vector. With a 1e-10 threshold it is still 10–220× slower up to n = 24, at a
  fidelity bound of 1 − 6e-8. It reaches n = 32 (34 s under load, peak χ 91, total
  discarded weight 1e-7), which the state vector cannot hold (64 GiB).
- **Where the time goes.** The cost model puts almost all of QFT's cost in the
  Jacobi SVD of matrices up to 2χ × 2χ; this was not profiled. QR preconditioning (Jacobi on the small triangular factor
  only) is the first optimisation to try. It is listed as a follow-up in
  `docs/DESIGN.md`.
