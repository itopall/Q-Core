# MPS backend: vectorised Jacobi and QR, blocked parallel sweeps (#71)

After #63 the SVD still took 83–89 % of MPS time (`mps-speedup.md`), and
`DESIGN.md` named a blocked or parallel Jacobi with a fixed reduction order as the
next step. This note measures that and what turned out to matter more: how the
inner loops are compiled.

## Method

- Same machine as before (i7-13650HX, 20 threads, 24 MiB L3), but shared: other
  sessions ran benchmarks the whole time, with load averages of 11–33. Wall-clock
  runs of the same binary varied by up to 2× between runs.
- So whole-circuit numbers come from an A/B harness: the circuits of `mps_bench`,
  built once from `main` (1c06124, the MPS code after #64) and once from this branch,
  run alternately, 4 rounds × 3 runs each, keeping the minimum of the 12. The minimum
  is robust against preemption, not against a busy hyper-thread sibling, so the
  ratios matter more than the absolute times.
- Stage timings use temporary timers inside `linalg`, and Jacobi-only numbers a
  temporary in-crate test on graded `n × n` matrices (singular values `e^{-27.6 c/n}`,
  1 down to 1e-12, like an MPS split), minimum of 11–101 runs. Both were removed
  before the commit.

## Where the time went

QFT, n = 16, threshold 1e-16, one run, before the QR change below:

| stage | ms |
|---|---|
| pivoted QR in `svd` (the preconditioner) | 177 |
| Jacobi sweeps | 245 (one thread), 196 (blocked parallel) |
| `U = Q V₁` and `V†` | 56 |
| other QRs (MPS canonical form, operator path) | 85 |
| total | 588 |

So the Householder QR was close to half of the time, not just the Jacobi sweeps.

## What was tried

1. **Fixed-order sums.** An inner product with one running sum is bound by the
   latency of its additions. Every sum now keeps 8 partial sums (`LANES`): element
   `e` goes to lane `e mod 8`, and the lanes are added pairwise. The order depends
   only on the length, so it is the same on every CPU and thread count.
2. **Split columns.** Jacobi and QR copy the matrix once into column-major storage
   with each column's real parts followed by its imaginary parts. All loops then run
   over contiguous `f64`: the QR no longer walks the columns of a row-major matrix,
   and complex products need no shuffles.
3. **AVX2 build, one call per column pair.** As in `kernels.rs`, the loops are
   written once (`inner`) and compiled again with AVX2 and without FMA (`avx2`), so
   both builds round the same way. Compiling the whole sweep loop with AVX2 was only
   10–15 % faster than the old code. Calling the AVX2 kernel once per column pair
   (and once per column in the QR) was 1.3–2.4× faster:

   | n | old | AVX2 sweep loop | AVX2 per pair | scalar, split columns |
   |---|---|---|---|---|
   | 8 | 0.0065 ms | 0.0062 | 0.0050 | 0.0067 |
   | 16 | 0.046 | 0.041 | 0.029 | 0.046 |
   | 32 | 0.36 | 0.32 | 0.20 | 0.37 |
   | 64 | 2.96 | 2.73 | 1.54 | 3.25 |
   | 128 | 25.9 | 22.3 | 11.3 | 27.7 |
   | 254 | 228 | 198 | 94 | 247 |

   On a CPU without AVX2 the split layout alone is 0–10 % slower than before.
4. **Cache blocking.** Visiting the pairs block by block (blocks of 4–32 columns)
   left the Jacobi time unchanged within 1 % at every size: the sweeps are bound by
   arithmetic, not memory.
5. **Round-robin (tournament) ordering on threads.** `n/2` disjoint pairs per step,
   one fork-join per step. It needs 10–12 sweeps instead of 6–8 for the cyclic order,
   and the fork-joins cost more than the parallel work saves below n ≈ 190. Dropped.
6. **Blocked round-robin on threads** (`sweeps_blocked`, kept). Columns form blocks
   of 8; each step pairs the blocks by the circle method, and each task rotates every
   column of one block against every column of the other in cyclic order (the pairs
   inside a block in the first step). Every pair is still visited once per sweep, and
   the tasks of a step share no column, so the result does not depend on the thread
   count. It needs 9–11 sweeps instead of 7, but runs on all cores: 2.1× faster than
   the sequential kernel at n = 254 and 1.2× at n = 128 in the Jacobi-only test.

## Timings

`main` against this branch with the parallel path off ("sequential") and on from
128 columns (the default). Times in ms, minimum of 12 runs.

| circuit | n | main | sequential | default | speed-up | 64 | 192 |
|---|---|---|---|---|---|---|---|
| ghz | 1000 | 0.36 | 0.40 | 0.40 | 0.9× | — | — |
| brickwork-d8 | 26 | 7.00 | 5.06 | 5.07 | 1.4× | 4.93 | 4.95 |
| brickwork-d8 | 128 | 61.13 | 31.68 | 31.44 | 1.9× | 31.44 | 31.29 |
| ising-10 | 26 | 5.90 | 3.98 | 3.89 | 1.5× | 3.88 | 3.87 |
| ising-10 | 128 | 27.20 | 22.52 | 22.39 | 1.2× | 22.25 | 22.32 |
| qaoa-ring-p1 | 26 | 0.28 | 0.29 | 0.29 | 1.0× | — | — |
| qaoa-ring-p1 | 128 | 1.68 | 1.75 | 1.75 | 1.0× | — | — |
| qft | 12 | 51.41 | 34.23 | 34.22 | 1.5× | 35.61 | 34.22 |
| qft | 16 | 1233.59 | 611.77 | 456.02 | 2.7× | 559.30 | 608.43 |
| qft (1e-10) | 16 | 231.61 | 176.16 | 134.12 | 1.7× | 150.74 | 138.85 |
| qft (1e-10) | 20 | 1448.79 | 640.33 | 646.78 | 2.2× | 886.42 | 682.76 |
| qft (1e-10) | 24 | 4057.49 | 1818.00 | 1711.41 | 2.4× | 2125.02 | 1858.67 |

GHZ and QAOA rows: minimum of 600 and 300 runs in a separate check. Max χ is
unchanged on every row; discarded weights change only in the last digits (e.g.
brickwork 26: 5.7e-33 → 4.7e-33).

## Reading

- Every circuit with χ ≥ 9 is 1.2–2.7× faster than after #64; QFT gains most
  because its splits are large.
- GHZ at n = 1000 is about 0.04 ms (10 %) slower and the QAOA ring (χ = 4) up to
  4 %: its 4 × 2 and 8 × 8 splits pay for the copy into split columns and the extra
  buffers. Below 8 columns both paths run the same code, so a separate small-matrix
  path would be needed to win that back; it was not worth the code.
- The parallel path adds 1.3× on QFT-16 (χ = 127, splits up to 254 × 254) and
  little elsewhere: most splits stay below 128 columns. 64 is slower than
  sequential on QFT because of the extra sweeps; 192 gains less than 128. The
  machine was fully loaded during these runs, so on an idle machine the parallel
  path likely gains more; that was not measured.
- With the QR vectorised as well, the profile above no longer has one dominant
  stage; a further gain needs fewer sweeps (for example a second QR before Jacobi,
  Drmač's "QR twice") rather than faster loops.
- The automatic backend choice (#70, `auto-backend.md`) set its MPS thresholds
  from the MPS speed after #64. MPS is now 1.2–2.7× faster on χ ≥ 9, so those
  thresholds may need re-measuring; this change does not retune them.

## Accuracy and determinism

- All existing MPS tests pass: amplitudes agree with the state vector within 1e-12
  on the 120 random circuits and the fusion family, and `fixtures/aer/m7_mps.json`
  still matches Aer within 1e-10.
- New `linalg` tests: the blocked path reconstructs `A` within 1e-12 with orthonormal
  `U` and `V` (even and odd block counts, a short last block); it gives the same bits
  on 1, 2, 3 and 8 threads; the AVX2 and scalar builds give the same bits for QR
  (with and without pivoting) and for the SVD; the sums follow the documented lane
  order (a crafted input gives 2 in that order, 1.5 for a running sum, 3 for lanes
  added left to right).
- New MPS test (ignored by default, about 2 minutes in a debug build, 6 s in
  release): a 14-qubit QFT without truncation (χ = 64, so the blocked path runs)
  agrees with the state vector within 1e-12 and gives the same amplitudes on 1 and
  4 threads.
- Results differ from the previous version by rounding, so MPS counts for a seed may
  differ from #64 in rare cases. For this version they do not depend on the thread
  count or CPU features.

Mutation checks: each change below fails at least one test.

| mutation | failing tests |
|---|---|
| lanes added left to right instead of pairwise | 1 |
| real part of the inner product as a `rayon` parallel sum | 3 (thread count, AVX2 vs scalar, lane order) |
| blocked path skips the pairs inside each block | 1 |
| inner product without the conjugate | 7 |

## Follow-up: a second QR before Jacobi (#140, dropped)

The reading above named Drmač's "QR twice" as the way to fewer sweeps. It was
measured on `main` after #136 and dropped.

**Variant.** After the pivoted QR `A P = Q R`, an unpivoted QR of `R†`, `R† = Q₂ R₂`,
then Jacobi on the lower triangular `X = R₂† = U₃ S V₃†`. So `R† = (Q₂ V₃) S U₃†`:
the old `U₁` becomes `Q₂ V₃` (one extra `n × n` product) and the old `V₁` is `U₃`.
The rest of `svd` was unchanged; the small (`n < 8`) unpreconditioned path too.

**Method.** A temporary example timed the MPS run of one circuit (minimum of 2–30
runs after one warm-up), with the variant switched by an environment variable, so
both sides ran the same binary. Each repetition ran the current code, the variant
and the current code again as a same-code control, in an order rotated per
repetition; 5 repetitions per circuit, every triple under the shared benchmark lock
so no other benchmark of this machine ran at the same time. Same CPU as above
(i7-13650HX, 20 threads); 1-minute load 5–19 (median 9.6) from other sessions and
the memory service. Both the switch and the example were removed afterwards.

**Sweeps.** Counted on one run per circuit, only in the SVDs that go through the QR
preconditioner (`n ≥ 8`), the final sweep that rotates nothing included:

| circuit | n | SVDs | sweeps per SVD, current | second QR |
|---|---|---|---|---|
| qft | 16 | 608 | 4.10 | 3.80 |
| qft (1e-10) | 20 | 815 | 4.07 | 3.79 |
| brickwork-d8 | 128 | 307 | 4.58 | 4.22 |
| ising-10 | 128 | 861 | 3.18 | 2.71 |
| qaoa-ring-p1 | 128 | 123 | 4.21 | 4.00 |

The pivoted QR already leaves Jacobi about 3–4.5 sweeps, one of which only checks
convergence; the second QR saves 0.2–0.5 of them (5–15 %).

**Timings.** ms, median [min–max] over the 5 repetitions; ratios are the median of
the per-repetition ratios.

| circuit | n | current | second QR | control | second QR / current | control / current |
|---|---|---|---|---|---|---|
| ghz | 1000 | 0.56 [0.51–0.59] | 0.52 [0.51–0.72] | 0.59 [0.51–0.72] | 1.01× [0.93–1.23] | 1.02× [1.01–1.22] |
| qaoa-ring-p1 | 128 | 1.90 [1.77–2.59] | 1.97 [1.95–2.65] | 1.93 [1.77–2.76] | 1.10× [1.02–1.19] | 1.00× [0.87–1.45] |
| ising-10 | 128 | 22.40 [22.27–31.06] | 25.63 [25.47–29.87] | 22.38 [22.24–26.44] | 1.14× [0.96–1.14] | 1.00× [0.85–1.03] |
| brickwork-d8 | 26 | 4.98 [4.95–6.84] | 5.28 [5.26–6.72] | 4.96 [4.95–6.54] | 1.06× [0.98–1.07] | 1.00× [0.96–1.02] |
| brickwork-d8 | 128 | 31.76 [31.19–37.92] | 32.98 [32.58–41.53] | 31.49 [31.21–39.86] | 1.04× [1.02–1.10] | 0.99× [0.98–1.05] |
| qft | 16 | 426.6 [415.3–586.3] | 472.5 [461.9–623.8] | 440.0 [416.1–540.8] | 1.10× [1.06–1.14] | 0.98× [0.92–1.06] |
| qft (1e-10) | 20 | 556.8 [540.5–582.4] | 629.5 [618.3–659.9] | 553.6 [551.7–581.0] | 1.14× [1.08–1.14] | 0.99× [0.95–1.05] |
| qft (1e-10) | 24 | 1480.6 [1426.6–1547.3] | 1624.3 [1605.6–1712.0] | 1509.7 [1436.2–1549.4] | 1.10× [1.07–1.13] | 1.00× [0.97–1.03] |

**Reading.** The control stays within 2 % in the median, the variant is 4–14 %
slower on every circuit with χ ≥ 4 (GHZ, χ = 2, never reaches the preconditioned
path). An extra `n × n` Householder QR and an `n × n` product cost about as much as
one sweep, and the variant saves less than half of one. Max χ was unchanged and
discarded weights differed only in the last digits (QAOA 128: 2.450e-30 →
2.401e-30), so accuracy was not what decided it; the variant was never a candidate
for landing, and counts per seed were not compared. The automatic backend choice's
MPS thresholds (`auto-backend.md`) stay as they are: the MPS code is unchanged.

The other candidate, the operator path for non-diagonal distant gates, was not
measured: it needs a new contraction path, and the diagonal case suggests little
gain. With both set aside, no further SVD speed-up is planned.
