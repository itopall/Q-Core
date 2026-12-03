# DensityMatrix backend: noisy runs and the 16×16 error kernel

**Change:** the 16×16 superoperator kernel (`kernels::apply_4q`, every two-qubit
gate error on the density matrix) handles 8 groups of 16 amplitudes at once, with
their values in split real and imaginary arrays, and has an AVX2 build like the
other kernels. Per group and output the arithmetic is unchanged
(`acc = 0; acc += x · v[l]` over the row's nonzero entries in column order, the
complex product written out as `num_complex` computes it, no FMA), so ρ is
bitwise identical to the previous kernel's on every option, and counts per seed do
not change.

This is also the first timing of the built backend; the M8 design figures
(`density-matrix-model.md`) came from the prototype.

## How it was checked

- `kernels::tests::the_batched_16x16_kernel_matches_the_one_group_loop_bitwise`:
  the new kernel against the one-group loop of #78 (kept in the test), bit for
  bit, on 9 qubit sets (every relative order, adjacent and spread qubits, fewer
  groups than lanes, pieces split by the 4096-amplitude block), a dense and a
  sparse random matrix each, sequential and parallel, scalar and AVX2. It fails on
  a deliberate mutation of the summation order
  (`ar = (ar + xr·vr) − xi·vi` instead of `ar += xr·vr − xi·vi`) and on a wrong
  group index.
- End to end: an FNV hash of ρ's bits from `examples/dm_bench.rs hash` for both
  circuits, n = 4, 6, 8, 10, 12, and the three noise models below, with AVX2 on
  and off (n = 12 with AVX2 only), built from `main` and from this change: all 54
  hashes equal.
- `tests/density_matrix.rs` (bitwise independence from every `SimOptions`, the
  dense `Σ K ρ K†` reference, the Aer fixtures within 1e-10) passes unchanged.

## Setup

`cargo run --release -p qcore-sim --example dm_bench [n ...]`: median of 3 runs
after one warm-up, milliseconds, from |0⟩⟨0| (the allocation included), default
`SimOptions`. Circuits are the M8 prototype's: `random-d20` (20 layers of random
pairs; cx, cz, cp or two random one-qubit gates) and the benchmark QFT. Noise:

- `none`: noiseless;
- `dep`: depolarizing p = 0.01 after every one- and two-qubit gate (the two-qubit
  error is a Pauli channel: 64 of 256 superoperator entries nonzero);
- `t1t2`: thermal relaxation (T1 = 50, T2 = 70, t = 1) after every one-qubit gate
  and `TwoQubitKrausChannel::product` of two of them after every two-qubit gate
  (36 nonzero entries).

Machine: i7-13650HX (20 threads, 24 MiB L3), shared with another session's builds
and tests (load average 5–23 during the runs), so single cells move by 10–30 %;
the old and new builds ran interleaved per n, and conclusions rest on the
pattern across rows. n = 14 (4 GiB) was not run: 8 GiB was free and other jobs
were running.

## Results

All cores. Old → new for the noisy columns; the last column is the new kernel
with `QCORE_DM_SIMD=0` (scalar), dep / t1t2.

| circuit | n | gates (1q/2q) | none | dep | t1t2 | dep / none | new scalar |
|---|---|---|---|---|---|---|---|
| random-d20 | 8 | 82/39 | 3.0 | 8.8 → 7.9 (−10 %) | 8.5 → 8.5 (0 %) | 2.93 → 2.63 | 9.7 / 7.8 |
| random-d20 | 9 | 106/37 | 8.0 | 18.5 → 17.1 (−8 %) | 19.9 → 16.6 (−17 %) | 2.31 → 2.14 | 17.5 / 17.3 |
| random-d20 | 10 | 110/45 | 23.9 | 60.0 → 50.3 (−16 %) | 63.1 → 49.8 (−21 %) | 2.51 → 2.10 | 57.4 / 53.9 |
| random-d20 | 11 | 120/50 | 134.0 | 341.6 → 384.6 (+13 %)¹ | 343.5 → 442.9 (+29 %)¹ | 2.55 → 2.87 | 396.7 / 386.6 |
| random-d20 | 12 | 126/57 | 714.5 | 1890.5 → 1691.9 (−11 %) | 2111.3 → 1690.1 (−20 %) | 2.65 → 2.37 | 1773.4 / 1792.8 |
| random-d20 | 13 | 160/50 | 2618.3 | 8573.3 → 7801.8 (−9 %) | 8207.0 → 7762.8 (−5 %) | 3.27 → 2.98 | 8390.9 / 8463.1 |
| qft | 8 | 16/32 | 2.5 | 5.0 → 4.5 (−10 %) | 4.1 → 4.6 (+12 %) | 2.00 → 1.80 | 4.6 / 4.3 |
| qft | 9 | 18/40 | 5.2 | 10.8 → 9.5 (−12 %) | 10.8 → 9.0 (−17 %) | 2.08 → 1.83 | 9.2 / 8.7 |
| qft | 10 | 20/50 | 13.1 | 38.0 → 30.1 (−21 %) | 40.0 → 31.4 (−22 %) | 2.90 → 2.30 | 31.4 / 29.1 |
| qft | 11 | 22/60 | 118.0 | 327.4 → 190.6 (−42 %) | 287.9 → 173.3 (−40 %) | 2.77 → 1.62 | 194.5 / 228.9 |
| qft | 12 | 24/72 | 737.6 | 1353.1 → 885.2 (−35 %) | 1303.5 → 868.9 (−33 %) | 1.83 → 1.20 | 932.8 / 914.0 |
| qft | 13 | 26/84 | 2797.9 | 4821.0 → 3676.2 (−24 %) | 4653.8 → 3912.5 (−16 %) | 1.72 → 1.31 | 4183.8 / 4109.1 |

The dep / none ratio uses the old build's noiseless time for both sides.

¹ Load noise: two more interleaved runs of n = 11 gave random-d20 dep
383.6 → 339.0 and 368.5 → 342.1 (−12 %, −7 %), t1t2 362.4 → 327.4 and
366.8 → 358.0 (−10 %, −2 %), and qft dep 219.4 → 175.4 and 217.8 → 173.6
(−20 %, −20 %).

One thread (`RAYON_NUM_THREADS=1`):

| circuit | n | none | dep | t1t2 | dep / none |
|---|---|---|---|---|---|
| random-d20 | 8 | 5.9 | 22.1 → 17.2 (−22 %) | 20.9 → 17.2 (−18 %) | 3.75 → 2.92 |
| random-d20 | 9 | 26.0 | 92.8 → 75.7 (−18 %) | 94.2 → 71.9 (−24 %) | 3.57 → 2.91 |
| random-d20 | 10 | 143.4 | 436.7 → 402.6 (−8 %) | 473.8 → 333.5 (−30 %) | 3.05 → 2.81 |
| qft | 8 | 3.1 | 11.5 → 8.9 (−23 %) | 10.7 → 8.0 (−25 %) | 3.71 → 2.87 |
| qft | 9 | 14.0 | 52.1 → 35.8 (−31 %) | 58.9 → 35.3 (−40 %) | 3.72 → 2.56 |
| qft | 10 | 80.8 | 296.8 → 170.4 (−43 %) | 298.9 → 173.5 (−42 %) | 3.67 → 2.11 |

The kernel alone (`kernels::tests::kernel16_timings`, ignored test, one thread,
a 20-qubit vector, i.e. ρ of 10 qubits, ms per pass):

| matrix | one group at a time | batched, scalar | batched, AVX2 | one 4×4 pass |
|---|---|---|---|---|
| Pauli pattern (56 nonzero) | 5.3 | 3.2–3.3 | 2.3–2.5 | 1.6–3.1 |
| dense (223 nonzero) | 15.1 | 7.4–7.5 | 4.3–4.5 | 1.6–3.1 |

("One group at a time" is the test's reference loop, the #78 arithmetic without
its piece splitting; the 4×4 pass is the existing dense two-qubit kernel, on a low
and a middle pair.
4, 8 and 16 lanes time the same within 5 %; 8 is kept.)

## Read-off

- The built backend's noisy overhead is smaller than the prototype measured:
  1.7–3.3× a noiseless run on all cores before this change (up to 3.8× on one
  thread; the design record quoted 2.9–6.1×), 1.2–3.0× after it (up to 2.9×).
- The 16×16 kernel itself is 2.2× (Pauli) to 3.4× (dense) faster; a Pauli error
  pass now costs about one 4×4 pass. Whole runs gain 5–43 %: most on the QFT
  (every gate a two-qubit `cp` with an error), least on `random-d20` at n ≥ 11.
- The AVX2 build gains 25–40 % on the kernel in cache, but nothing measurable in
  whole runs on all cores: there the passes are memory-bound.
- What remains of `random-d20`'s noisy cost is not the 16×16 kernel: an error
  after every one-qubit gate stops fusion, so each one-qubit gate is its own pass,
  and each noisy two-qubit gate adds a full pass to its two cheap ones.

## Product channels as two 4×4 passes: not done

The design follow-up proposed applying product two-qubit channels (independent
one-qubit errors, `TwoQubitKrausChannel::product`) as two 4×4 passes. Measured
against the batched kernel it would lose: a product of two one-qubit channels has
at most 16 × 16 nonzero superoperator entries but typically far fewer (36 for the
thermal relaxation pair above, the same order as a Pauli channel's 64), so it
already runs at about one 4×4 pass, and two 4×4 passes cost twice that plus a
second read and write of ρ. It would also change ρ by rounding (a different
summation), and with it, possibly, counts per seed. It is not implemented.

Options that remain, both of which change ρ by rounding and therefore need an
explicit decision:

- fold a noisy two-qubit gate into its error's 16×16 pass (`S_err · (U ⊗ U*)`,
  the prototype's "composed" variant), saving the gate's row and column passes;
- multiply consecutive noisy one-qubit gates on one qubit into one 4×4
  superoperator pass (fusion across errors).
