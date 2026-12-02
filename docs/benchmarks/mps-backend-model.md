# MPS backend (M7): design record and cost model

**Status:** implemented in #51 with the design below. Measurements of the built
backend are in `mps-backend.md`. Three changes were made during implementation:

- Phases on 3+ qubits use a bond-dimension-2 operator instead of merged sites, so
  their size is not capped.
- No logical → physical layout is kept, because swap-back routing restores the order
  after every gate.
- One-qubit fusion is left for later.

**Recommendation: implement** (issue #44) a third `Backend`, `MpsBackend`, with:

- site tensors in mixed canonical form;
- Aer's truncation rule (relative discarded weight ≤ 1e-16 by default, optional bond
  cap) and the discarded weight reported with every run;
- swap routing that moves a qubit back after each non-neighbour gate;
- sequential sampling from the canonical form;
- a self-written one-sided Jacobi SVD, with all per-gate work sequential.

Where it pays:

- **Low-entanglement circuits.** Chains, shallow nearest-neighbour layers, Trotter
  steps and QAOA on sparse graphs keep the bond dimension at 2–16 at any n here. At
  n = 24–26, Aer's MPS runs them about 600–8000× faster than Aer's state vector on one
  thread. At 64–1000 qubits it takes 8–131 ms in under 1 MiB, where a state vector
  would need 2^68 bytes or more.
- **Not the two benchmark circuits.** The bond dimension of random-d20 grows like
  2^(n/2), and its MPS is already larger than the state vector at n = 8. MPS is 15–160×
  slower there.
- **QFT is a middle case.** On the benchmark's product input it needs a bond
  dimension of 127 at n = 16 when exact. With a 1e-10 threshold the peak stays at
  71–84 for n = 20–32, at a total discarded weight of 1e-7 or less. That makes
  n = 32 feasible, which no state vector here can hold (64 GiB), but MPS stays slower
  than Q-Core's state vector at least up to 26 qubits.

The cost follows entanglement, not n, so the runtime should not pick MPS by qubit count.
The user selects the backend.

Evidence comes from `tools/mps_model.py`. It holds a NumPy prototype with the
proposed semantics, checked against qiskit's `Statevector`, and a Python model of
the Jacobi SVD. It also times Aer's `matrix_product_state` method against Aer's state
vector.

## Proposed design

### Representation

- One site tensor `A[k]` of shape `(χ_{k-1}, 2, χ_k)` per physical position `k`,
  stored as a flat `Vec<Complex64>` (row-major `l, s, r`), `χ_{-1} = χ_{n-1} = 1`.
  Memory is `16 · Σ 2 χ_{k-1} χ_k` bytes instead of `16 · 2^n`.
- A logical → physical layout, as in qubit remapping, so the routing rule can
  change without touching the IR; with swap-back routing it stays the identity
  between gates.
- Mixed canonical form with one orthogonality centre `c`: sites left of `c` are
  left-orthonormal, sites right of it right-orthonormal. The centre moves by QR
  (Householder, self-written next to the SVD). With the rest orthonormal, local
  norms are global norms, so truncation weights, measurement probabilities and Kraus
  probabilities `‖K_i ψ‖²` are all computed on one or two sites.
- `MpsOptions { max_bond: Option<usize>, truncation_threshold: f64 }`, defaults
  `None` and `1e-16`, Aer's names and semantics
  (`matrix_product_state_max_bond_dimension`,
  `matrix_product_state_truncation_threshold`), so Aer runs as an
  approximate-mode reference with identical settings.

### Truncation and how it is reported

After each two-site SVD (singular values `s_1 ≥ … ≥ s_m`, `W = Σ s_i²`):

1. drop the smallest values while their squared sum stays ≤ `threshold · W`;
2. then keep at most `max_bond` values;
3. rescale the kept values to weight `W` and add the dropped share
   `ε = Σ_dropped s_i² / W` to the state's running total.

With the rest of the chain orthonormal, `ε` is exactly the squared distance
between the state before and after that cut (normalised), and the fidelity with the
untruncated state is bounded below by `Π (1 − ε_j) ≥ 1 − Σ ε_j`. The state
exposes `TruncationReport { discarded_weight: Σ ε_j, fidelity_lower_bound,
max_bond_reached, truncations }`; a batch run returns it next to the counts
(`MpsBackend::run_with_report`), and `Backend::run_shot` keeps its signature. An
option `on_truncation: Allow | Error` (default `Allow`, threshold-only drops never
count) makes exact runs fail instead of silently approximating when the cap bites.
Noise trajectories report the maximum over shots.

### Gates

- One-qubit gate: `A[k][l, s, r] ← Σ_t U[s, t] A[k][l, t, r]`; it keeps
  canonicality, no SVD. Consecutive one-qubit gates fuse first (the existing
  single-qubit fusion pass).
- Two-qubit gate on neighbours `k, k+1`: move the centre to `k`, contract
  `Θ = A[k] A[k+1]` (`(2χ_l) × (2χ_r)`), apply the 4×4 matrix (diagonal gates
  `cz`/`cp` act element-wise), SVD, truncate, `A[k] ← U`, `A[k+1] ← S V†`; the
  centre ends at `k+1`. Cost `O(χ³)`: the contraction `4 χ_l χ_m χ_r` and an SVD
  of about `10 sweeps · 3.5 m n²` complex multiply-adds for `m ≥ n`.
- Non-neighbours: swap the far qubit next to the near one with adjacent SWAP
  updates, apply, and swap it back. Keeping the moved layout (as the state vector's
  remapping does) needs fewer swaps but measured worse: it scrambles the order the
  chain relies on and raised QFT's peak bond dimension 2× at n = 16 (table below).
- Multi-controlled phase on 3+ qubits (`mcp`): bring the qubits next to each other,
  contract their sites into one tensor, multiply by the diagonal and split it again
  with k−1 SVDs; it is limited by `2^(k+1) χ²` memory, so the backend caps k (e.g.
  at 10) and returns an error beyond.

### Measurement, reset and sampling

- Mid-circuit measure / reset: move the centre to the qubit, `p0 = ‖A[k][:, 0, :]‖²`,
  draw once from `SeededRng`, project and renormalise (reset then applies X if 1).
  No SVD; canonicality holds.
- Terminal measurements (decision 5's sampled path): move the centre to position
  0 once, then per shot walk the chain with a χ-vector: for each site the two
  branch vectors `v·A[k][:, s, :]`, their squared norms give the conditional
  probability, one draw picks the bit, the vector is renormalised. `O(n χ²)` per shot.
  The walk stops after the last measured position (the rest is right-orthonormal
  and sums to one); an unmeasured qubit before it gets a draw whose bit is dropped,
  which keeps the marginal exact. The prototype checks the conditionals' product
  against `|ψ_x|²` for every bitstring.
- Noise: Pauli trajectories insert gates as today; Kraus channels compute
  `p_i = ‖K_i A[k]‖²` at the centre; readout errors are unchanged. Everything goes
  through `SeededRng`.
- Expectation values of Pauli sums: transfer-matrix contraction per term,
  `O(n χ³)`; a later MPO path can batch terms.

### SVD source

| option | dependency cost | determinism | verdict |
|---|---|---|---|
| `faer` 0.24.4 | a new tree of crates (SIMD layer `pulp` and others) | its docs call both `Par::Seq` and `Par::Rayon` "non portable across different platforms"; `pulp`'s x86-64-v3 level, chosen at run time, includes FMA | rejected: breaks "results must not depend on CPU features; no FMA" |
| `nalgebra` | a new tree of crates, including `matrixmultiply` | generic scalar code, but its dependency `matrixmultiply` selects an FMA+AVX2 `dgemm` kernel at run time (checked in its source); whether the complex SVD path reaches it was not checked; any upgrade can change rounding | rejected unless audited and pinned; no gain over writing one |
| self-written one-sided Jacobi (Hestenes) | none (roughly 250 lines with Householder QR) | plain sequential `Complex64` arithmetic; Rust never contracts `a * b + c` into FMA on its own; identical on any thread count or CPU | **chosen** |

Jacobi is slower than bidiagonalisation (about 8–14 sweeps, measured below) but
computes small singular values to high relative accuracy, which is what the
truncation rule reads, and it is short enough to test exhaustively. If profiling at
large χ shows the SVD dominating, a QR-preconditioned Jacobi (QR first, Jacobi on
the `n × n` factor) or a blocked variant is the next step, still self-written.

Determinism: all MPS work per gate is sequential. Parallelism, if ever, splits
the element-wise contraction only (the same rule as the state vector's kernels),
never the SVD sweeps or reductions. A seed then gives the same counts on any thread
count and CPU for a given Q-Core version and `MpsOptions`. Results differ from the
state vector by rounding only when no truncation happens.

### Capabilities and runtime choice

`Capabilities { max_qubits: e.g. 1024 by default (configurable), mid_circuit_measurement:
true, noise: true }`. The runtime does not pick MPS automatically in this milestone:
the user chooses it (`run_on`), because whether it wins depends on entanglement, not
on n alone (table below). An automatic rule can come later from the measured
bond-dimension growth.

## Testing plan

1. **Exact agreement with the state vector** (threshold 0, no cap): every
   gate, routing in both directions, global phase, n = 1–12, the benchmark and
   chain circuits, amplitudes within 1e-12; property tests on random circuits.
2. **Sampling:** the conditionals' product equals `|ψ_x|²` for every bitstring at
   n ≤ 10 (1e-12); counts for a fixed seed are fixed (golden test) and identical on
   1 and N threads; chi-square against exact probabilities.
3. **Truncation:** analytic cases (GHZ never truncates; a cap of 1 on a Bell
   pair discards exactly 1/2); reported discarded weight bounds the measured
   infidelity against the state vector at n ≤ 16.
4. **Aer reference at larger n:** fixtures from `AerSimulator(method=
   "matrix_product_state")` with the same threshold and cap (expectation values
   and bond dimensions) for chains up to ~64 qubits, within 1e-10 in exact mode;
   generated by `tools/gen_aer_fixtures.py`, never hand-edited.
5. **Stabilizer cross-check:** Clifford circuits on 100+ qubits agree with
   `StabilizerState` Pauli expectations exactly (±1/0 within 1e-12).
6. **Mutation checks:** swapped gate index order, wrong centre after a split,
   truncation without renormalisation, an off-by-one in the sampling walk and a
   Jacobi rotation with the wrong phase sign must each fail a test before it is
   trusted (the prototype already shows the first one).

## Evidence

Machine: 13th Gen Intel Core i7-13650HX (20 threads, 24 MiB L3, 23 GiB RAM),
qiskit 2.6.2, qiskit-aer 0.17.2, NumPy 2.2.6. Other build jobs shared the machine
(load average about 14), so timings are medians of 3 runs after a warm-up, and both
simulators run on one thread. All-core state-vector runs varied by 3× between
repeats under that load. Bond dimensions, swap counts and discarded weights do not
depend on load.

### Prototype checks (`--check`, run before every mode)

- Prototype amplitudes against qiskit's `Statevector`: worst deviation 1.5e-14
  (limit 1e-12). This covers qft, random-d20, brickwork-d4, ising-10 and
  qaoa-ring-p1 at n = 2, 3, 5 and 8, with both routing rules and no truncation.
  The transpiler's global phase is carried.
- Sequential sampling on random-d20, n = 8:
  - the product of the conditionals equals |ψ_x|² within 1.1e-15 for all 256
    bitstrings;
  - 20 000 shots give χ² = 263 for 233 degrees of freedom (limit dof + 5σ = 341).
- Mutation: swapping the gate's index order in the two-site update fails the
  state-vector check.
- The Jacobi SVD matches LAPACK's singular values within 1e-12 relative.

### Bond dimension, memory and arithmetic (`--profiles`)

How to read the columns:

- *max chi* is the largest bond dimension during the run;
- *mean bond* and *MPS memory* describe the final state;
- *discarded weight* is Σε over all truncations;
- *swaps* count adjacent SWAP updates for non-neighbour gates;
- *model MACs* are complex multiply-adds of the proposed Rust code: contractions plus
  10 Jacobi sweeps × 3.5 m n² per SVD;
- *prototype s* is NumPy/LAPACK wall time and is indicative only.

Routing swaps the qubit back after each gate.

| circuit | n | threshold | max chi | mean bond | MPS memory | state vector memory | discarded weight | 2q gates | swaps | model MACs | prototype s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qft | 8 | 1e-16 | 16 | 4.7 | 5 KiB | 4 KiB | 4.2e-16 | 32 | 136 | 3.90e+06 | 0.01 |
| qft | 8 | 1e-10 | 15 | 3.9 | 3 KiB | 4 KiB | 1.2e-09 | 32 | 136 | 2.79e+06 | 0.01 |
| qft | 12 | 1e-16 | 59 | 5.9 | 13 KiB | 64 KiB | 4.4e-15 | 72 | 500 | 1.10e+08 | 0.06 |
| qft | 12 | 1e-10 | 39 | 4.3 | 7 KiB | 64 KiB | 6.8e-09 | 72 | 500 | 5.45e+07 | 0.07 |
| qft | 16 | 1e-16 | 127 | 6.5 | 22 KiB | 1 MiB | 1.6e-14 | 128 | 1232 | 2.16e+09 | 0.74 |
| qft | 16 | 1e-10 | 59 | 4.7 | 11 KiB | 1 MiB | 1.8e-08 | 128 | 1232 | 5.22e+08 | 0.30 |
| qft | 20 | 1e-10 | 71 | 5.3 | 18 KiB | 16 MiB | 3.4e-08 | 200 | 2460 | 2.43e+09 | 0.63 |
| qft | 24 | 1e-10 | 79 | 5.5 | 23 KiB | 256 MiB | 5.2e-08 | 288 | 4312 | 6.45e+09 | 1.27 |
| qft | 32 | 1e-10 | 84 | 5.8 | 34 KiB | 64 GiB | 9.3e-08 | 512 | 10400 | 1.60e+10 | 3.16 |
| random-d20 | 8 | 1e-16 | 16 | 6.3 | 11 KiB | 4 KiB | 5.5e-30 | 88 | 388 | 2.22e+07 | 0.06 |
| random-d20 | 10 | 1e-16 | 32 | 10.2 | 43 KiB | 16 KiB | 1.6e-29 | 156 | 938 | 2.94e+08 | 0.15 |
| random-d20 | 12 | 1e-16 | 64 | 17.1 | 171 KiB | 64 KiB | 1.5e-28 | 126 | 808 | 1.48e+09 | 0.41 |
| random-d20 | 14 | 1e-16 | 128 | 29.2 | 683 KiB | 256 KiB | 1.5e-28 | 132 | 1112 | 4.81e+09 | 1.94 |
| ghz | 16 | 1e-16 | 2 | 2.0 | 2 KiB | 1 MiB | 0.0e+00 | 15 | 0 | 8.70e+03 | 0.00 |
| ghz | 64 | 1e-16 | 2 | 2.0 | 8 KiB | 2^68 B | 0.0e+00 | 63 | 0 | 3.75e+04 | 0.01 |
| ghz | 256 | 1e-16 | 2 | 2.0 | 32 KiB | 2^260 B | 0.0e+00 | 255 | 0 | 1.53e+05 | 0.02 |
| brickwork-d4 | 16 | 1e-16 | 4 | 3.7 | 7 KiB | 1 MiB | 4.3e-33 | 30 | 0 | 1.35e+05 | 0.01 |
| brickwork-d4 | 32 | 1e-16 | 4 | 3.9 | 15 KiB | 64 GiB | 2.2e-32 | 62 | 0 | 3.21e+05 | 0.01 |
| brickwork-d4 | 64 | 1e-16 | 4 | 3.9 | 31 KiB | 2^68 B | 2.9e-32 | 126 | 0 | 6.93e+05 | 0.02 |
| brickwork-d4 | 128 | 1e-16 | 4 | 4.0 | 63 KiB | 2^132 B | 7.0e-32 | 254 | 0 | 1.44e+06 | 0.05 |
| brickwork-d8 | 16 | 1e-16 | 16 | 11.5 | 75 KiB | 1 MiB | 1.6e-31 | 60 | 0 | 5.74e+06 | 0.02 |
| brickwork-d8 | 16 | 1e-10 | 16 | 10.3 | 59 KiB | 1 MiB | 1.9e-10 | 60 | 0 | 3.37e+06 | 0.01 |
| brickwork-d8 | 32 | 1e-16 | 16 | 13.8 | 203 KiB | 64 GiB | 6.6e-31 | 124 | 0 | 1.77e+07 | 0.03 |
| brickwork-d8 | 32 | 1e-10 | 16 | 13.0 | 178 KiB | 64 GiB | 5.1e-10 | 124 | 0 | 1.34e+07 | 0.03 |
| brickwork-d8 | 64 | 1e-16 | 16 | 14.9 | 459 KiB | 2^68 B | 1.6e-30 | 252 | 0 | 4.16e+07 | 0.06 |
| brickwork-d8 | 64 | 1e-10 | 16 | 14.1 | 406 KiB | 2^68 B | 1.2e-09 | 252 | 0 | 3.02e+07 | 0.06 |
| brickwork-d8 | 128 | 1e-16 | 16 | 15.4 | 969 KiB | 2^132 B | 1.6e-16 | 508 | 0 | 8.88e+07 | 0.12 |
| brickwork-d8 | 128 | 1e-10 | 16 | 14.5 | 852 KiB | 2^132 B | 1.7e-09 | 508 | 0 | 6.66e+07 | 0.11 |
| ising-10 | 16 | 1e-16 | 9 | 7.3 | 27 KiB | 1 MiB | 1.1e-15 | 150 | 0 | 4.83e+06 | 0.03 |
| ising-10 | 16 | 1e-10 | 6 | 5.2 | 13 KiB | 1 MiB | 2.5e-10 | 150 | 0 | 1.58e+06 | 0.03 |
| ising-10 | 32 | 1e-16 | 9 | 8.2 | 68 KiB | 64 GiB | 2.8e-15 | 310 | 0 | 1.25e+07 | 0.06 |
| ising-10 | 32 | 1e-10 | 6 | 5.6 | 31 KiB | 64 GiB | 5.9e-10 | 310 | 0 | 3.79e+06 | 0.06 |
| ising-10 | 64 | 1e-16 | 9 | 8.6 | 149 KiB | 2^68 B | 6.2e-15 | 630 | 0 | 2.79e+07 | 0.13 |
| ising-10 | 64 | 1e-10 | 6 | 5.8 | 67 KiB | 2^68 B | 1.3e-09 | 630 | 0 | 8.23e+06 | 0.12 |
| ising-10 | 128 | 1e-16 | 9 | 8.8 | 311 KiB | 2^132 B | 1.3e-14 | 1270 | 0 | 5.87e+07 | 0.28 |
| ising-10 | 128 | 1e-10 | 6 | 5.9 | 139 KiB | 2^132 B | 2.7e-09 | 1270 | 0 | 1.71e+07 | 0.25 |
| qaoa-ring-p1 | 16 | 1e-16 | 4 | 3.7 | 7 KiB | 1 MiB | 9.7e-31 | 16 | 28 | 2.82e+05 | 0.00 |
| qaoa-ring-p1 | 32 | 1e-16 | 4 | 3.9 | 15 KiB | 64 GiB | 2.9e-30 | 32 | 60 | 6.62e+05 | 0.01 |
| qaoa-ring-p1 | 64 | 1e-16 | 4 | 3.9 | 31 KiB | 2^68 B | 1.8e-30 | 64 | 124 | 1.42e+06 | 0.02 |
| qaoa-ring-p1 | 128 | 1e-16 | 4 | 4.0 | 63 KiB | 2^132 B | 2.2e-29 | 128 | 252 | 2.94e+06 | 0.03 |

routing: keep the moved layout ('keep') vs swap back after each gate ('back')
| circuit | n | swaps keep | swaps back | max chi keep | max chi back |
|---|---|---|---|---|---|

Routing (`--profiles`, second table; threshold 1e-16):

| qft | 16 | 704 | 1232 | 256 | 127 |
| random-d20 | 12 | 310 | 808 | 64 | 64 |
| qaoa-ring-p1 | 32 | 60 | 60 | 4 | 4 |

Reading:

- **Low-entanglement families stay flat.**
  - The bond dimension is set by the circuit's structure, not by n: GHZ 2,
    brickwork-d4 and QAOA ring 4, Ising (10 Trotter steps) 9, brickwork-d8 16.
  - Memory and arithmetic therefore grow linearly in n.
  - The threshold 1e-10 halves Ising's arithmetic (χ 9 → 6) for 3e-9 discarded
    weight at n = 128.
- **random-d20 saturates.** χ = 2^(n/2) at every n tried, discarding nothing. Its
  MPS is 2.7× the state vector's memory at n = 8–14.
- **QFT's cost is in the middle of the run, not at the end.** The final state is close
  to a product (mean bond about 5), but the swap chains of the controlled phases raise
  the peak.
  - Exact, the peak follows 2^(n/2) at n ≤ 12 (16, 59) and reaches 127 at n = 16.
  - With a 1e-10 threshold the peak grows slowly (59 → 84 from n = 16 to 32), at a
    fidelity bound of 1 − 9.3e-8 at n = 32.
- **Routing.** Keeping the moved layout, as the state vector's qubit remapping does,
  needs 40–62 % fewer swaps. But it scrambles the qubit order along the chain and
  doubles QFT's peak bond dimension at n = 16 (256 vs 127). In one ad-hoc prototype run
  at n = 16 that took 108 s against 1.9 s. Swap-back routing is the default; a smarter router can come
  later.

### Jacobi SVD (`--jacobi`)

One-sided Jacobi, rotating column pairs until every pair is orthogonal to 1e-15
relative:

| matrix | sweeps (mean of 5) | max relative error vs LAPACK |
|---|---|---|
| 16×16 random complex | 8.2 | 2.0e-15 |
| 32×32 random complex | 9.2 | 3.9e-15 |
| 64×64 random complex | 10.8 | 8.6e-15 |
| 128×64 random complex | 10.0 | 8.9e-15 |
| 128×128 random complex | 12.0 | 1.7e-14 |
| 16×16 to 16×32 Θ from brickwork-d8, n = 24 (5 matrices) | 8–14 | ≤ 1.8e-15 |

The cost model uses 10 sweeps. Each sweep costs about 3.5 m n² complex multiply-adds
(n(n−1)/2 pairs, three inner products and one rotation of length m each).

### Aer: MPS vs state vector (`--timings`)

Both run on one thread. The circuit is the same gate list in Q-Core's basis, and
the result is ⟨I…I⟩, so neither side returns amplitudes. Aer's MPS uses its defaults:
threshold 1e-16, no bond cap.

| circuit | n | aer statevector (ms) | aer MPS (ms) | MPS / SV |
|---|---|---|---|---|
| qft | 12 | 4.9 | 42.7 | 8.65× |
| qft | 16 | 23.6 | 485.6 | 20.58× |
| qft | 20 | 388.8 | 2676.5 | 6.88× |
| qft | 24 | 8395.7 | 8216.1 | 0.98× |
| random-d20 | 12 | 9.2 | 135.2 | 14.63× |
| random-d20 | 16 | 46.7 | 7563.9 | 161.89× |
| brickwork-d8 | 16 | 23.0 | 6.3 | 0.28× |
| brickwork-d8 | 20 | 343.4 | 8.1 | 0.02× |
| brickwork-d8 | 24 | 6588.5 | 9.7 | 0.00× |
| brickwork-d8 | 26 | 28734.8 | 10.6 | 0.00× |
| brickwork-d8 | 64 | — (2^68 B) | 27.0 | — |
| brickwork-d8 | 128 | — (2^132 B) | 55.5 | — |
| ising-10 | 16 | 66.1 | 15.7 | 0.24× |
| ising-10 | 20 | 1019.6 | 20.1 | 0.02× |
| ising-10 | 24 | 19662.6 | 23.9 | 0.00× |
| ising-10 | 26 | 85846.2 | 26.1 | 0.00× |
| ising-10 | 64 | — (2^68 B) | 65.5 | — |
| ising-10 | 128 | — (2^132 B) | 131.1 | — |
| qaoa-ring-p1 | 16 | 7.2 | 2.3 | 0.31× |
| qaoa-ring-p1 | 20 | 95.5 | 2.7 | 0.03× |
| qaoa-ring-p1 | 24 | 1870.5 | 3.2 | 0.00× |
| qaoa-ring-p1 | 26 | 7902.9 | 3.4 | 0.00× |
| qaoa-ring-p1 | 64 | — (2^68 B) | 8.3 | — |
| qaoa-ring-p1 | 128 | — (2^132 B) | 14.3 | — |
| ghz | 24 | 1730.2 | 0.8 | 0.00× |
| ghz | 26 | 7530.3 | 0.9 | 0.00× |
| ghz | 1000 | — (2^1004 B) | 15.0 | — |

### Expected Q-Core MPS time (estimate, not a measurement)

The model's multiply-adds are turned into time at 0.5–1 ns each. That is an assumed
rate for scalar, FMA-free Rust on one core: a complex multiply-add is 8 flops, and the
compiler can vectorise some of the loops. As a check, Aer's measured brickwork-d8
run at n = 128 implies about 0.6 ns per modelled multiply-add.

| circuit | n | threshold | model MACs | estimate | Aer MPS, measured | Q-Core state vector |
|---|---|---|---|---|---|---|
| qaoa-ring-p1 | 128 | 1e-16 | 2.9e6 | 1.5–3 ms | 14.3 ms | impossible (2^132 B) |
| ising-10 | 128 | 1e-16 | 5.9e7 | 30–60 ms | 131 ms | impossible |
| brickwork-d8 | 128 | 1e-16 | 8.9e7 | 45–90 ms | 55.5 ms | impossible |
| random-d20 | 14 | 1e-16 | 4.8e9 | 2.4–4.8 s | — (16 qubits: 7.6 s) | ≤ 14 ms (`m3-statevector.md`) |
| qft | 24 | 1e-10 | 6.5e9 | 3–6.5 s | 8.2 s (exact) | 0.80 s, all cores (`batched-permutation.md`) |
| qft | 32 | 1e-10 | 1.6e10 | 8–16 s | — | impossible here (64 GiB) |

So the backend is worth building for the circuits it is meant for. If profiling shows
the SVD dominating at large χ, a QR step before Jacobi (Jacobi on the n × n factor
only) is the first optimisation.

## Open points for the owner

- Report API: `MpsBackend::run_with_report` next to the unchanged `Backend` trait
  (proposed), or a report field on a new batch-result type for all backends.
- Default `max_qubits` (proposed 1024; memory is bounded by χ, not n) and whether
  a bond cap should be on by default (proposed: off, as in Aer).
- `mcp` on 3+ qubits: the merged-site method with a cap on k (proposed), or an MPO.
- `Session` and the Python bindings would come after the batch backend, as for the
  stabilizer backend.
