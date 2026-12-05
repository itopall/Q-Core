# DensityMatrix backend: folding noisy gates into superoperator passes

**Question:** the first known follow-up of `docs/DESIGN.md` (after #93,
`density-matrix-noise.md`): noisy runs on the density matrix cost 1.2–3.0× a
noiseless one because fusion stops at every gate error. Does folding noisy gates
into superoperator passes remove that cost, and what does it do to ρ and to counts
per seed?

## Candidates

Today a noisy one-qubit gate is one 4×4 pass `S_err · (U ⊗ U*)` on `(q, q+n)`, and a
noisy two-qubit gate is the gate's row pass, its conjugate column pass and the
error's 16×16 pass on `(a, b, a+n, b+n)`. A prototype (env switch, not committed)
measured three variants, each including the previous one:

- **fold-2q:** a noisy two-qubit gate with a numeric 4×4 matrix (`cx`, `cz`, `swap`,
  two-qubit `cp`/`mcp`) and a two-qubit error becomes one 16×16 pass
  `S_err · (U ⊗ U*)`. These gates are monomial, so the product keeps the error's
  sparsity (64 nonzero entries for a Pauli channel, 36 for the thermal pair below).
- **+chain-1q:** consecutive noisy one-qubit gates on a qubit multiply into one 4×4
  superoperator, applied when something else touches the qubit (or at the end).
- **+fold-1q:** pending one-qubit superoperators on the two qubits of a folded
  two-qubit gate go into its 16×16 pass as `S_err · (U ⊗ U*) · (S_a ⊗ S_b)`, which
  makes the matrix denser.

## Model

Passes over ρ (each a full read and write of 16 · 4^n bytes, the memory-bound cost
on all cores) and complex products per amplitude (the arithmetic, summed over
passes; nonzero entries per row), counted by the prototype on the benchmark circuits
of `density-matrix-noise.md`:

| circuit | n | noise | current | fold-2q | +chain-1q | +fold-1q | noiseless |
|---|---|---|---|---|---|---|---|
| random-d20 | 8 | dep | 199 / 288 | 121 / 276 | 83 / 197 | 43 / 201 | 96 / 117 |
| random-d20 | 10 | dep | 245 / 371 | 155 / 356 | 107 / 253 | 49 / 247 | 167 / 196 |
| random-d20 | 12 | dep | 297 / 401 | 183 / 384 | 117 / 250 | 63 / 194 | 210 / 185 |
| qft | 8 | dep | 112 / 134 | 48 / 120 | 47 / 116 | 32 / 106 | 79 / 74 |
| qft | 10 | dep | 170 / 190 | 70 / 168 | 69 / 164 | 50 / 149 | 119 / 99 |
| qft | 12 | dep | 240 / 255 | 96 / 222 | 95 / 218 | 72 / 198 | 167 / 125 |

(passes / products per amplitude; `t1t2` has the same passes and 5–10 % fewer
products.) Expected: fold-2q removes every phase and permutation pass of a noisy
run (QFT −60 % passes, random-d20 −38 %) at almost the same arithmetic, so it should
help QFT most; chain-1q halves the 4×4 passes of random-d20, whose layers put one-qubit
gates on the same qubit back to back; fold-1q cuts the passes again by 2–3× at equal
arithmetic. With cache blocking, passes on qubits below the chunk share one sweep of
memory, so pass counts overstate the memory cost for small n; only measurement
decides.

## Setup

`examples/dm_bench.rs` (median of 3 runs after one warm-up per cell, ms, from
|0⟩⟨0|, default `SimOptions`, AVX2 on), circuits and noise models as in
`density-matrix-noise.md`. Five configurations per series: `old` (a binary built from
`main` at 198403e) and the prototype binary with the switch at `current` (same code
path as `main`: the same-code control), fold-2q, +chain-1q and +fold-1q. Each series
(one n, one repetition) ran all five back to back, in reverse order on even
repetitions, under the shared benchmark lock (`flock ~/.cache/qcore-bench.lock`) so no
other session's benchmark ran at the same time; 3 repetitions; cells are the median
[min–max] of the three per-series medians. Machine: i7-13650HX (20 threads), shared
with other sessions' builds and tests: load average 5.1–18.6 before and after the
configurations. A first run without the lock overlapped other benchmarks (load 22.8)
and was discarded.

The prototype's ρ at `current` is bitwise equal to `main`'s (`dm_bench hash`, both
circuits, n = 6 and 10, all three models).

## Results

All cores, `dep`:

| circuit | n | old | control | fold-2q | +chain-1q | +fold-1q | noiseless |
|---|---|---|---|---|---|---|---|
| random-d20 | 8 | 11.2 [10.5–11.9] | 12.0 [11.9–12.0] (+7 %) | 10.5 [9.2–11.0] (−6 %) | 7.5 [7.1–7.5] (−33 %) | 6.1 [5.6–6.6] (−46 %) | 4.0 |
| random-d20 | 10 | 90.8 [87.2–94.3] | 95.5 [95.3–115.5] (+5 %) | 84.6 [78.7–89.2] (−7 %) | 60.9 [54.1–66.6] (−33 %) | 40.7 [36.7–40.8] (−55 %) | 39.2 |
| random-d20 | 12 | 1884 [1874–2039] | 1893 [1891–2094] (0 %) | 1816 [1814–1979] (−4 %) | 917 [906–991] (−51 %) | 748 [743–796] (−60 %) | 735 |
| qft | 8 | 5.8 [5.6–7.7] | 6.6 [6.3–6.6] (+14 %) | 4.5 [4.4–4.8] (−22 %) | 4.4 [4.1–4.9] (−24 %) | 4.5 [3.8–4.6] (−22 %) | 2.6 |
| qft | 10 | 54.4 [51.7–57.5] | 50.8 [49.1–61.3] (−7 %) | 41.3 [40.0–42.3] (−24 %) | 39.9 [39.7–100.9] (−27 %) | 38.5 [33.6–40.8] (−29 %) | 24.1 |
| qft | 12 | 1014 [1012–1108] | 1022 [1016–1109] (+1 %) | 871 [865–928] (−14 %) | 862 [859–922] (−15 %) | 857 [848–928] (−16 %) | 637 |

All cores, `t1t2`:

| circuit | n | old | control | fold-2q | +chain-1q | +fold-1q |
|---|---|---|---|---|---|---|
| random-d20 | 8 | 12.2 [11.0–12.5] | 11.7 (−4 %) | 9.7 (−20 %) | 7.9 (−35 %) | 6.1 [6.0–7.7] (−50 %) |
| random-d20 | 10 | 91.7 [85.7–103.5] | 92.1 (0 %) | 80.4 (−12 %) | 59.7 (−35 %) | 39.4 [38.9–39.8] (−57 %) |
| random-d20 | 12 | 1885 [1875–2015] | 1874 (−1 %) | 1811 (−4 %) | 914 (−52 %) | 742 [738–787] (−61 %) |
| qft | 8 | 5.3 [5.3–5.8] | 6.4 (+21 %) | 4.6 (−13 %) | 3.9 (−26 %) | 4.1 [3.9–4.4] (−23 %) |
| qft | 10 | 57.7 [49.7–59.5] | 52.8 (−8 %) | 40.0 (−31 %) | 41.6 (−28 %) | 37.9 [33.5–39.0] (−34 %) |
| qft | 12 | 1012 [1009–1106] | 1015 (0 %) | 864 (−15 %) | 851 (−16 %) | 859 [856–926] (−15 %) |

One thread (`RAYON_NUM_THREADS=1`), +fold-1q against old:

| circuit | n | dep | t1t2 | noiseless |
|---|---|---|---|---|
| random-d20 | 8 | 16.4 → 8.3 (−49 %) | 16.2 → 7.6 (−53 %) | 6.0 |
| random-d20 | 10 | 325.5 → 136.1 (−58 %) | 326.7 → 134.2 (−59 %) | 136.3 |
| qft | 8 | 7.6 → 5.2 (−32 %) | 7.4 → 5.2 (−30 %) | 3.2 |
| qft | 10 | 180.5 → 117.2 (−35 %) | 174.5 → 119.9 (−31 %) | 73.3 |

(fold-2q alone on one thread: random-d20 −6 to −9 %, qft −16 to −27 %; +chain-1q:
random-d20 −32 to −36 %, qft −18 to −23 %.) Noiseless runs do not take the new path
and time the same in every configuration (within the control's spread).

The control row moves by up to ±14 % at n ≤ 10 (cells of 3–100 ms under load 5–19)
and by ≤ 1 % at n = 12; the conclusions rest on effects of 15–60 % that repeat in
every repetition, both noise models and both thread counts.

## Rounding

ρ from each variant against `current` (both circuits, n = 6, 8, 10, all three models;
`dm_bench dump`, prototype only): the largest entry-wise difference is 8.4·10⁻¹⁷
(+fold-1q, random-d20, n = 6), trace and Hermiticity errors stay at the level of the
current code (≤ 7.4·10⁻¹⁵ and ≤ 3·10⁻¹⁷), and 100 000 samples from the diagonal with
seed 7 gave identical counts in all 18 noisy cases. Counts per seed can still change
in principle: a draw that falls within ~10⁻¹⁶ of a cumulative boundary moves to the
neighbouring outcome. The Aer fixture tests (`tests/density_matrix.rs`,
`delay_noise.rs`, `noise_rules.rs`) pass within 1e-10 with each variant.

## Read-off

- All three variants win; +fold-1q wins most: −46 to −61 % on random-d20 and −15 to
  −34 % on QFT on all cores, −30 to −59 % on one thread. A noisy random-d20 now costs
  about one noiseless run at n = 10–12 (1.0×, was 2.3–2.6×), a noisy QFT 1.3–1.7×
  (was 1.6–2.3×).
- The pass count predicts the order (QFT gains from fold-2q, random-d20 from the
  one-qubit chains) but overstates small-n gains: cache blocking already shares sweeps
  below the chunk.
- QFT's remaining cost is the 16×16 pass itself (every gate a noisy `cp`); fold-1q
  adds nothing there because its one-qubit gates are few.
- It changes ρ by rounding (~10⁻¹⁷) and may change counts per seed between versions,
  so it needed an explicit decision before it was implemented.

## Decision and implementation (#139)

The owner approved +fold-1q as decision 6's noisy-gate folding (`docs/DESIGN.md`): it
runs only with `fuse` on, so `fuse` off keeps one pass per op, bitwise as before. The
implementation (`density.rs`, the cursor's `waiting` superoperators and
`DensityMatrix::apply_folded`) differs from the prototype only there: the prototype
also folded with `fuse` off.

Checks:

- `dm_bench hash` (both circuits, n = 4, 6, 8, 10, three models): with
  `QCORE_DM_FUSE=0`, AVX2 on and off, all hashes equal `main`'s (f571fd2); with fusion
  on, the 16 noisy cases change and the 8 noiseless ones do not.
- `tests/density_matrix.rs`: the dense `Σ K ρ K†` reference (1e-12, every
  `SimOptions` including the default) and the Aer fixtures (1e-10) pass unchanged;
  `folded_noisy_gates_are_bitwise_identical_for_every_execution_option` (fusion on:
  threads, chunks, remapping, SIMD) and
  `folding_matches_unfused_runs_around_measurements_and_resets` (folded against
  `fuse` off within 1e-12, same drawn bits, ρ Hermitian with trace 1, under the
  reference model and a model of amplitude damping that differs on the two qubits,
  which commutes with no gate) are new.
- Mutations, each caught by at least one test: the error after the gate instead of
  before it, the one-qubit superoperators on swapped qubits (in the Kronecker
  product, or in the waiting slots), the waiting chain multiplied in the wrong order,
  waiting superoperators not applied before a measurement, reset or other op, and
  folding only on the AVX2 build. The first survived the reference model alone (its
  depolarizing channel commutes with every unitary), which is why the second model
  was added.

## The implementation, timed

`old` (198403e) against the built implementation, both circuits, all cores, under the
lock, interleaved as above. Other sessions' tests and the local memory service
(`llama-server`, about two cores) ran outside the lock, so the load average was high;
the noiseless column runs the same code in both builds and serves as the control.

Run 1, n = 10 and 12, 3 repetitions (load 7.1–20.3, rising during the run):

| circuit | n | old dep | new dep | old t1t2 | new t1t2 | noiseless (control) |
|---|---|---|---|---|---|---|
| random-d20 | 10 | 54.1 [49.7–55.4] | 20.7 [19.8–21.8] (−62 %) | 50.3 | 20.5 (−59 %) | 29.3 → 28.9 (−1 %) |
| qft | 10 | 29.2 [28.4–33.8] | 18.3 [16.7–20.1] (−37 %) | 28.2 | 18.3 (−35 %) | 13.3 → 11.9 (−11 %) |

(n = 12 of this run is not used: its control moved by +12 % with the load.)

Run 2, n = 12, 5 repetitions (load 13.2–18.8, steady):

| circuit | old dep | new dep | old t1t2 | new t1t2 | noiseless (control) |
|---|---|---|---|---|---|
| random-d20 | 1611.8 [1559.6–1625.0] | 619.4 [611.4–634.6] (−62 %) | 1590.1 | 623.2 (−61 %) | 655.4 → 640.2 (−2 %) |
| qft | 808.1 [788.8–836.1] | 708.2 [705.2–716.6] (−12 %) | 806.3 | 707.7 (−12 %) | 641.9 → 593.5 (−8 %) |

The implementation confirms the prototype on random-d20 (−59 to −62 %; noisy now
0.7–1.0× a noiseless run). On the QFT the gain shrinks with n: −35 to −37 % at
n = 10, and at n = 12 −12 % of which the control accounts for −8 %, so about −4 %
(noisy / noiseless 1.26 → 1.19 within the run). There the 16×16 error pass of every
`cp` is the cost, and folding only removes the two cheap phase passes beside it.
