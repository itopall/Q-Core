# DensityMatrix backend (M8): design record and cost model

**Status:** approved by the owner (#74, PR #77), with the answers to the open
points recorded at the end, and implemented in #78 with this design. Changes
during implementation:

- Diagonal and X-shaped one-qubit gates run as a row pass and a column pass (the
  state vector's cheap scale and swap kernels) instead of a dense 4×4 pass.
- Shots share the ops before the first measurement of any kind (the design said
  before the first non-terminal one), which is simpler and differs only when a
  terminal measurement comes before a non-terminal one; with only terminal
  measurements the whole run is shared, as designed.
- `Session::density_matrix` also returns |ψ⟩⟨ψ| for state-vector and MPS sessions.

**Recommendation: implement** a fourth `Backend`, `DensityMatrixBackend`, that
stores ρ as a 2n-qubit vector and drives it with the state vector's own kernel
queue (fusion, SIMD, cache blocking, qubit remapping, the determinism rules):

- one-qubit gates as one 4×4 superoperator pass `U ⊗ U*` on `(q, q+n)`;
- two-qubit gates as a pass on the row qubits and a conjugate pass on the column
  qubits, with the existing cheap kernels (cx and swap move amplitudes, cz and cp
  scale them);
- every gate error as its superoperator `Σ K ⊗ K*` from `NoiseModel::kraus_for`:
  4×4 on `(q, q+n)` through the existing two-qubit kernel, folded into the gate's
  own pass; 16×16 on `(a, b, a+n, b+n)` through one new kernel that skips zero
  entries (a Pauli channel has 64 of 256);
- reset as a channel, terminal measurements sampled once from the diagonal,
  non-terminal measurements sampled and projected per shot;
- a hard limit of 14 qubits (4 GiB), 12 by default (256 MiB).

Evidence: a prototype of every layout in
`crates/qcore-sim/src/statevector/dm_layout_bench.rs` (a test-only module that
drives the real kernels), checked against |ψ⟩⟨ψ| from the state vector within
1e-12, with trace 1 and purity below 1 under noise, and a mutation (the column
conjugate dropped from the 16×16 superoperator) that the check catches. Timings
with `cargo test --release -p qcore-sim --lib dm_layout_timings -- --ignored --nocapture`.

## Layout

ρ is a vector of `4^n` complex numbers, i.e. a 2n-qubit "state". Qubit `q` of the
circuit is two qubits of that vector: `q` (column index) and `q + n` (row index).
With the row index in the high bits, `vec[r · 2^n + c] = ρ[r][c]`, which is ρ in
row-major order: the Python array (`numpy.ndarray` of shape `(2^n, 2^n)`) is a
plain copy and `diag(ρ)` sits at stride `2^n + 1`. (The prototype put rows in the
low bits; the kernels see the same work either way, the pairs `(q, q+n)` only
swap roles.)

`(UρU†)[r][c] = Σ U[r][r'] ρ[r'][c'] U*[c][c']`, so a gate is `U` on the row
qubits and `U*` on the column qubits: two independent state-vector passes, or one
pass of `U ⊗ U*` on both. A channel `Σ K ρ K†` cannot be split into a row pass and
a column pass; it is one pass of its superoperator `S = Σ K ⊗ K*` on the gate's
row and column qubits: `4×4` for one qubit, `16×16` for two.

### Variants measured

| Variant | One-qubit gate | Two-qubit gate | Error after a gate |
|---|---|---|---|
| `rowcol` | row pass + column pass (the 2n-qubit circuit through `run_ops`: fusion, blocking, remapping all apply) | row pass + column pass | separate superoperator pass |
| `super1` | one `U ⊗ U*` pass on `(q, q+n)`, consecutive gates on a qubit multiplied first | row pass + column pass | — |
| `super2` | as `super1` | one 16×16 pass on `(a, b, a+n, b+n)` | — |
| noisy `rowcol+chan` | `rowcol`, then the 4×4 error pass | `rowcol`, then the 16×16 error pass | separate pass |
| noisy `composed` | one pass of `S_err · (U ⊗ U*)` | one 16×16 pass of `S_err · (U ⊗ U*)` | folded into the gate |

Noise in the timings: depolarizing p = 0.01 after every gate (one- and
two-qubit), the densest Pauli case.

### Cost per gate (model)

Per element of ρ, counting complex multiplications and full read-write passes:

| Gate | `rowcol` | `super1` | `super2` / composed |
|---|---|---|---|
| dense 1q `U` | 2 passes, 4 mul | 1 pass, 4 mul | 1 pass, 4 mul |
| cx, swap | 2 half-passes, 0 mul | same | 1 pass, 1 mul (permutation, zeros skipped) |
| cz, cp | 2 quarter-passes | same | 1 pass, 1 mul |
| fused 2q block | 2 passes, 8 mul | same | 1 pass, up to 16 mul |
| 1q error | +1 pass, 4 mul | — | 0 extra (folded) |
| 2q Pauli error | +1 pass, 4 mul | — | 0 extra (folded, 4 mul when sparse) |
| 2q general Kraus error | +1 pass, 16 mul | — | 0 extra (folded, 16 mul) |

`super1` halves the passes of one-qubit gates at equal arithmetic, so it can only
gain when a pass is memory-bound, i.e. from about n = 11 (ρ ≥ 64 MiB, beyond L3).
The 16×16 pass gathers 16 scattered elements per group and is the only kernel the
state vector does not have; on cheap two-qubit gates (cx, cz, cp) it replaces two
quarter- or half-passes with a full gather pass, so it loses on unitary gates and
is worth it only where it is unavoidable: two-qubit errors.

### Timings

Milliseconds, fastest of 5 runs after a warm-up, starting from |0⟩⟨0| (the
allocation is included). The machine (20 threads, 2 MiB L2 per core, 24 MiB L3)
was shared with other build and benchmark jobs (load average 10–35), so a median
was unusable: two earlier median runs moved by up to 10× between neighbouring
rows. The minimum is stable; conclusions rest on ratios within a row.
`random-d20` is a Q-Core analogue of the benchmark's
`random_circuit(n, 20, max_operands=2)`; `qft` is the benchmark QFT.

One thread (`RAYON_NUM_THREADS=1`), n = 8–10 (ρ 1–16 MiB):

| circuit | n | gates (1q/2q) | rowcol | super1 | super2 | noisy rowcol+chan | noisy composed |
|---|---|---|---|---|---|---|---|
| random-d20 | 8 | 82/39 | 5.5 | 6.4 | 12.2 | 31.7 | 20.3 |
| random-d20 | 9 | 106/37 | 22.4 | 23.5 | 47.2 | 131.6 | 90.2 |
| random-d20 | 10 | 110/45 | 141.5 | 130.4 | 259.0 | 634.5 | 405.6 |
| qft | 8 | 16/32 | 3.0 | 3.2 | 8.1 | 13.1 | 9.7 |
| qft | 9 | 18/40 | 13.5 | 14.1 | 39.9 | 60.5 | 47.5 |
| qft | 10 | 20/50 | 75.7 | 78.1 | 200.4 | 314.6 | 225.3 |

All cores, n = 11–13 (ρ 64 MiB – 1 GiB):

| circuit | n | gates (1q/2q) | rowcol | super1 | super2 | noisy rowcol+chan | noisy composed |
|---|---|---|---|---|---|---|---|
| random-d20 | 11 | 120/50 | 147.4 | 146.9 | 588.5 | 1117.0 | 893.7 |
| random-d20 | 12 | 126/57 | 743.5 | 730.5 | 2363.4 | 5100.1 | 4061.6 |
| random-d20 | 13 | 160/50 | 3338.7 | 3284.7 | 12299.4 | 18785.0 | 13893.1 |
| qft | 11 | 22/60 | 123.5 | 115.6 | 414.2 | 665.6 | 553.6 |
| qft | 12 | 24/72 | 661.9 | 640.2 | 2007.8 | 3161.1 | 2055.9 |
| qft | 13 | 26/84 | 3136.1 | 2935.1 | 8276.6 | 13542.9 | 8503.7 |

Read-off:

- `super1` is 7–16 % behind `rowcol` at n = 8 (ρ fits in L2), within 8 % either
  way at n = 9–10, and 0.3–7 % ahead at n = 11–13. The pass saving is real but small: these circuits are dominated by
  two-qubit gates and the passes are not purely memory-bound.
- `super2` (16×16 pass for two-qubit gates) is 1.8–4.0× slower than `rowcol`.
- Folding errors into the gate pass (`composed`) is 1.2–1.6× faster than separate
  error passes. Even so a noisy run costs 2.9–6.1× the noiseless one (`composed` against `super1`), almost all of
  it in the two-qubit error passes (the scalar 16×16 kernel).
- n = 14 (4 GiB) was not measured: the shared machine had 4–7 GiB free. Time
  grew 3.4–4.7× per qubit from 12 to 13, so random-d20 at 14 is expected near
  15 s noiseless and 55 s with the noise above, on all cores.

### Decision

- **One-qubit gates: `super1`.** Close to `rowcol`, ahead once ρ leaves the
  cache (n ≥ 11), and it folds a one-qubit error into the same pass at no extra cost,
  which `rowcol` cannot.
- **Two-qubit gates: row pass + column pass** with the existing kernels. The
  prototype 16×16 kernel (`super2`) is 1.8–4.0× slower on unitary gates.
- **Gate errors: superoperator passes,** 4×4 (existing kernel, folded into the
  gate's pass) and 16×16 (one new kernel, zero entries skipped, scalar first;
  AVX2 like the other kernels later if it dominates). On the densest noise used
  here, noisy runs cost 2.9–6.1× a noiseless one, dominated by the two-qubit error
  passes; an AVX2 build of the 16×16 kernel is the first optimisation to try.
- **Fusion:** the n-qubit circuit goes through the existing `Fuser`; each fused
  kernel then becomes its row/column (or superoperator) passes. Fusion stops at a
  noisy op, as in the trajectory path.
- **Determinism:** every pass is one of the element-wise kernels, or the new
  16×16 one, which reads each group once and writes it once with a fixed
  summation order and no FMA; reductions (trace, probabilities, expectations) are
  sequential. Results therefore do not depend on threads, SIMD, blocking or
  remapping, and `tests/kernel_equivalence.rs` gets density-matrix cases.

Dedicated kernels that keep ρ as a matrix (touching each `(r, c)` once per gate
with `U` and `U*` inline) were not prototyped separately: per element they do the
same arithmetic as `super1` / `super2`, and the 2n-qubit view gives them
blocking, remapping and SIMD for free. Aer's density-matrix method also extends its
state-vector class.

## Noise

- **Gate errors.** `NoiseModel::kraus_for(op)` already returns every attached
  error (Pauli channels as `√p · P` plus `√(1 − Σp) · I`, Kraus channels, two-qubit
  Kraus channels in Qiskit's `x0 + 2·x1` order) for exactly the gates the
  trajectory backends put errors on. The superoperator is built once per distinct
  error and cached per op shape. No draws: noisy runs consume the generator only
  for measurements.
- **Readout errors** apply to the sampled bits exactly as on the state vector
  (same draw order per shot: the outcome first, then one draw per measured bit),
  not to ρ, as in Aer.
- **Errors on 3+-qubit `mcp`:** none, as in every backend (known follow-up).

## Measurement and reset

- **Reset** is the channel `{|0⟩⟨0|, |0⟩⟨1|}` on `(q, q+n)`, a 4×4 superoperator
  pass with no draw, as Aer's density matrix does. This is exact for counts and
  for `Session` (the outcome of a reset is never observed). Circuits whose only
  non-terminal operation is a reset still run once and are sampled.
- **Terminal measurements** (the existing `terminal_measurements` rule): one run,
  then `shots` draws from `max(0, Re ρ[i][i])` with the state vector's sampler
  (sorted draws, one per shot), so the same seed gives the same counts.
- **Non-terminal measurements** (a measured qubit used again): per shot, sample
  the outcome from the marginal of `diag(ρ)`, project rows and columns
  (`P ρ P`), renormalise by the outcome probability. The prefix before the first
  non-terminal measurement runs once and is cloned per shot. The alternative —
  dephasing and keeping one branch per outcome record — is exact without
  sampling but needs up to `2^k` copies of ρ for k mid-circuit measurements;
  Q-Core has no classical feed-forward yet, so it buys nothing the per-shot path
  cannot give and is left out.
- **`Session::measure`** samples and projects (the user sees one outcome, as on the
  state vector); **`Session::reset`** applies the channel.

## Interfaces

- `qcore_sim::DensityMatrix`: `zero`, `zero_with(options)`,
  `from_circuit(_with)` (noiseless), `run_circuit_with_noise`, `apply_kraus`,
  `measure`, `reset`, `probabilities`, `probability(q)`, `expectation(&Observable)`
  (`Tr(ρO)`, Pauli action on the row index, sequential sum), `trace`, `purity`,
  `matrix()` (row-major copy) and `num_qubits`. `HARD_MAX_QUBITS = 14`.
- `qcore_sim::DensityMatrixBackend`: `Backend` with `with_max_qubits` (default
  12, at most 14), `with_options(SimOptions)`, `with_noise(NoiseModel)`;
  capabilities: noise yes, mid-circuit measurement yes. It overrides `run_shots`
  to sample once for terminal measurements.
- `qcore_rt`: `run_on(&DensityMatrixBackend, …)` and the estimator through the
  `Backend` trait; `Session::with_density_matrix(n, seed, options, noise)`.
  `Session::amplitudes` returns a new `SimError::MixedState` on a density-matrix
  session; `probabilities`, `probability`, `expectation`, `sample` work, and
  `Session::density_matrix()` returns ρ.
- Python: `method="density_matrix"` for `run`, `estimate` and `Session`;
  `density_matrix(circuit, noise=None)` returns a `(2**n, 2**n)` `complex128`
  array; `Session.density_matrix()`. Exact noisy expectations come from
  `Session(..., method="density_matrix").expectation(terms)` after `apply`.
- `method="auto"` (#69, `qcore_sim::auto`) **never picks the density matrix.** It
  is the reference the other backends are checked against, not a fast path; its
  memory is 4^n, so a rule keyed on n would allocate gigabytes where the state
  vector needs kilobytes; and adding it to the rule would change the counts per
  seed that `auto` already gives for noisy circuits. A noisy circuit with
  terminal measurements, few qubits and many shots might run faster once on ρ
  than shot by shot as trajectories; whether `auto` should ever use that is a
  separate decision with its own measurement, not part of M8.

## Testing plan

- **Aer fixtures** (`tools/gen_aer_fixtures.py`, never hand-edited): for each M5
  noise circuit, Aer `density_matrix` ρ, probabilities and a set of Pauli
  expectations (`save_density_matrix`, `save_expectation_value`); Q-Core within
  1e-10. Per-gate and per-qubit rules (#66) and two-qubit Kraus get cases too.
- **Noiseless:** ρ equals |ψ⟩⟨ψ| from the state vector within 1e-12 on the random
  circuits of `mps_equivalence.rs` (every op form, distant gates, `mcp` on 3+
  qubits).
- **Invariants** (property tests): ρ Hermitian within 1e-12, trace 1 within 1e-12,
  purity ≤ 1, `Re ρ[i][i] ≥ −1e-15`, after random noisy circuits.
- **Trajectories vs exact:** state-vector and MPS noisy counts within 5σ of the
  density matrix's probabilities, replacing Aer as the reference for new noise
  cases.
- **Determinism:** counts per seed pinned; ρ bitwise equal across thread counts,
  SIMD on/off, block sizes and remapping (`kernel_equivalence.rs`).
- **Mid-circuit:** reset-only circuits match Aer's ρ; circuits with a reused
  measured qubit match Aer's counts within 5σ.
- **Mutation checks:** dropping the column conjugate, swapping the 16×16 basis
  order, and sampling the unprojected ρ after a mid-circuit measurement must each
  fail a test.

## Owner's answers to the open points

1. **Default qubit limit: 12** (256 MiB). The hard limit stays 14 (4 GiB), reached
   only through an explicit `with_max_qubits`. n = 14 was not measured; its cost
   above is extrapolated.
2. **`Session::amplitudes` on a density-matrix session returns an error**
   (`SimError::MixedState`): a mixed state has no amplitude vector.
3. **`expectation(..., noise=...)` is not routed to the density matrix.** Users
   choose it explicitly with `method="density_matrix"`, so existing results never
   change silently.
