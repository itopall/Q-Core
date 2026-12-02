# MPS backend: SVD preconditioning, gate fusion, operator path (#63)

Follow-ups from `mps-backend.md`: its cost model put almost all MPS time in the
Jacobi SVD. This note measures that first, then three changes, each measured on its
own where it could be separated.

## Method

- `cargo run --release -p qcore-sim --example mps_bench`, unchanged from
  `mps-backend.md`: median of 3 runs after a warm-up, MPS sequential, state vector on
  all cores. Same machine (i7-13650HX, 20 threads, 24 MiB L3).
- Baseline: `main` at 36e0d22 (same MPS code as v0.1.0). It reproduces the published
  table within a few percent.
- Load average was 3–9 during the runs (other jobs on the machine), so differences
  under about 5 % are noise.
- `perf` is not available to unprivileged users here (`perf_event_paranoid = 4`).
  The split of the time was measured instead with temporary timers around
  `linalg::svd` and `linalg::qr` and a sweep counter. They were removed before the
  commit.

## Where the time goes (baseline)

| circuit | total (ms) | SVD | QR | SVDs | sweeps per SVD |
|---|---|---|---|---|---|
| qft, n = 16 | 2374 | 94 % | 3 % | 1360 | 6.58 |
| qft (1e-10), n = 20 | 2622 | 95 % | 2 % | 2660 | 5.31 |
| ising-10, n = 128 | 105 | 91 % | 4 % | 2540 | 6.13 |

## Changes

1. **QR-preconditioned Jacobi SVD** (`linalg::svd`). For a matrix with at least 8
   columns (in its tall orientation): Householder QR with column pivoting, then the
   one-sided Jacobi on `R†`, then `U = Q V₁` and `V = P U₁` (Drmač–Veselić).
   - Within a sweep, column norms are updated in closed form (`‖w_i‖² − t·g`,
     `‖w_j‖² + t·g`) instead of being recomputed for every pair. They are recomputed
     exactly at the start of each sweep.
   - Sweeps per SVD drop from 6.6 to 3.6 on QFT and from 6.1 to 2.8 on Ising.
   - Below 8 columns the QR and the extra products cost more than the sweeps they
     save. The threshold was measured on 128–1000-qubit runs:

     | minimum columns | ghz 1000 | qaoa-ring 128 | brickwork 128 | ising 128 |
     |---|---|---|---|---|
     | 2 | 1.11 ms | 1.91 | 45.4 | 26.6 |
     | 4 | 0.42 | 1.82 | 45.5 | 26.5 |
     | **8** | 0.42 | 1.73 | 45.3 | 26.5 |
     | 16 | 0.44 | 2.77 | 46.0 | 37.7 |
     | never | 0.60 | 2.32 | 92.5 | 45.5 |

2. **Gate fusion** (`MpsOptions::fuse`, default on, runs without gate errors only).
   One-qubit gates fold into a pending matrix per qubit, then into the next
   two-qubit gate. Later gates on the same pair multiply into that block. Blocks on
   disjoint qubits stay open side by side. An op that needs one of their qubits, or a
   measurement or reset of one, applies them first. `rzz` (cx, rz, cx) becomes one
   SVD instead of two: Ising needs 1270 SVDs instead of 2540, and its peak χ drops
   from 10 to 9.

3. **Operator path for distant diagonal gates.** `cz`, `cp` and fused diagonal
   blocks on non-neighbours become a bond-dimension-2 operator over their span. A QR
   sweep and an SVD compression sweep follow, as for multi-controlled phases. This
   replaces `2d − 1` SVDs of `2χ × 2χ` with `d` QRs and `d` SVDs of `2χ × 4χ`.
   - QFT needs a third fewer SVDs (905 instead of 1360 at n = 16), but each one is
     larger, so the gain is small. It grows with distance: 2–5 % at n ≤ 24, 9 % at
     n = 32.
   - On the QAOA ring it is 15–25 %, because the wrap-around `rzz` spans the whole
     chain.

## Timings

Baseline, fusion + SVD without the operator path ("no op. path"), and all three
changes ("now"). Times in ms. The last two columns compare the baseline with "now".

| circuit | n | baseline | no op. path | now | speed-up | max χ | discarded weight |
|---|---|---|---|---|---|---|---|
| ghz | 24 | 0.01 | 0.02 | 0.01 | — | 2 → 2 | 0 → 0 |
| ghz | 26 | 0.01 | 0.03 | 0.02 | — | 2 → 2 | 0 → 0 |
| ghz | 1000 | 0.36 | 0.95 | 0.41 | 0.9× | 2 → 2 | 0 → 0 |
| brickwork-d8 | 20 | 10.59 | 4.92 | 4.75 | 2.2× | 16 → 16 | 9.5e-34 → 3.3e-33 |
| brickwork-d8 | 24 | 13.26 | 6.45 | 6.37 | 2.1× | 16 → 16 | 1.0e-33 → 5.4e-33 |
| brickwork-d8 | 26 | 15.05 | 7.09 | 6.91 | 2.2× | 16 → 16 | 1.2e-33 → 5.7e-33 |
| brickwork-d8 | 64 | 50.84 | 22.06 | 21.44 | 2.4× | 16 → 16 | 2.0e-33 → 9.3e-33 |
| brickwork-d8 | 128 | 104.68 | 45.92 | 44.71 | 2.3× | 16 → 16 | 1.1e-16 → 1.1e-16 |
| ising-10 | 20 | 12.04 | 3.31 | 3.22 | 3.7× | 10 → 9 | 3.4e-15 → 1.5e-15 |
| ising-10 | 24 | 15.38 | 4.27 | 4.20 | 3.7× | 10 → 9 | 4.5e-15 → 2.0e-15 |
| ising-10 | 26 | 17.06 | 4.59 | 4.53 | 3.8× | 10 → 9 | 5.0e-15 → 2.2e-15 |
| ising-10 | 64 | 49.67 | 12.92 | 12.74 | 3.9× | 10 → 9 | 1.5e-14 → 6.2e-15 |
| ising-10 | 128 | 104.21 | 26.76 | 26.44 | 3.9× | 10 → 9 | 3.1e-14 → 1.3e-14 |
| qaoa-ring-p1 | 20 | 0.83 | 0.47 | 0.39 | 2.1× | 4 → 4 | 1.6e-30 → 3.9e-31 |
| qaoa-ring-p1 | 24 | 1.16 | 0.38 | 0.31 | 3.7× | 4 → 4 | 1.8e-30 → 4.0e-31 |
| qaoa-ring-p1 | 26 | 1.24 | 0.42 | 0.31 | 4.0× | 4 → 4 | 2.9e-30 → 3.4e-31 |
| qaoa-ring-p1 | 64 | 3.06 | 1.00 | 0.84 | 3.6× | 4 → 4 | 3.7e-30 → 1.4e-30 |
| qaoa-ring-p1 | 128 | 6.37 | 1.96 | 1.71 | 3.7× | 4 → 4 | 1.1e-29 → 2.8e-30 |
| qft | 12 | 85.53 | 55.47 | 50.88 | 1.7× | 59 → 59 | 5.8e-15 → 5.3e-15 |
| qft | 16 | 2362.76 | 890.17 | 868.93 | 2.7× | 127 → 127 | 1.7e-14 → 1.4e-14 |
| qft (1e-10) | 16 | 476.87 | 238.04 | 227.34 | 2.1× | 61 → 61 | 1.6e-8 → 1.3e-8 |
| qft (1e-10) | 20 | 2528.81 | 1093.80 | 1044.34 | 2.4× | 72 → 71 | 3.3e-8 → 2.2e-8 |
| qft (1e-10) | 24 | 7205.73 | 3003.42 | 2882.84 | 2.5× | 81 → 79 | 5.7e-8 → 3.3e-8 |
| qft (1e-10) | 32 | 20774.12 | 8331.17 | 7592.13 | 2.7× | 91 → 85 | 1.0e-7 → 5.9e-8 |

The "no op. path" column was measured while the 8-column threshold was still 2. That
explains its GHZ row; the SVD threshold does not matter for the other rows (χ ≥ 4).

## Reading

- Every circuit with a bond dimension of 4 or more is 1.7–4.0× faster. Ising and the
  QAOA ring gain most, from both the SVD and fusion.
- GHZ is about 0.05 ms slower at n = 1000 (bookkeeping for blocks that never merge).
  At n = 24–26 the difference is below the timer's resolution.
- QFT is still 4–380× slower than the state vector up to n = 24. Its cost is the
  bond dimension it needs, not the per-SVD overhead.
- Profiled again with all three changes (at the threshold of 2), the SVD is still
  83–89 % of MPS time.

## Accuracy and determinism

- With the threshold at 0, amplitudes agree with the state vector within 1e-12 on
  120 random circuits, fused and unfused, and on a circuit family built for fusion
  (both qubit orders, disjoint and overlapping blocks, distant `rzz`/`cp`/`cz`, `mcp`
  and mid-circuit measurement).
- All `fixtures/aer/m7_mps.json` values still match Aer within 1e-10.
- New `linalg` tests cover the pivoted QR (it reconstructs `A P`, and `|R_jj|` does
  not increase) and singular values from 1 down to 1e-14, each recovered to rounding
  of the input. They also check rank-deficient splits in both orientations and that
  the results are bitwise reproducible.
- Every loop stays sequential and in a fixed order, with no FMA. The existing thread
  (1 vs 4) and repeat checks pass.
- **Fidelity bound.** The fidelity-bound test (`max_bond = 3`) failed once the cut
  sequence changed: the reported `Π (1 − ε)` was 2e-7 above the true fidelity. That
  product is not a bound for several cuts, because the error angles add. The report
  now gives `cos²(Σ arcsin √ε)`, which follows from the triangle inequality for the
  angle between states. For one cut the two values are the same.

Mutation checks: each change below fails at least one test.

| mutation | failing tests |
|---|---|
| operator path: diagonal entries indexed `f[s][ch]` | 4 |
| fusion: gate on the pair in reverse order not flipped | 6 |
| preconditioned SVD: pivot permutation ignored in `V†` | 2 |
| Jacobi: cached norm updated with the wrong sign | 1 |
