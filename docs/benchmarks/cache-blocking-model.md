# Cache blocking: cost model and recommendation

**Recommendation: implement** (issue #19), in-order blocking with chunks of 2^16–2^17
amplitudes, measured against `block-fusion-simd.md` before adoption. Expected gain
only where the state does not fit in cache (n ≥ 21–22).

## Method

`tools/fusion_model.py --blocking` records the kernel sequence the current fuser
emits for the benchmark circuits (random depth-20 and QFT, transpiled to Q-Core's
basis) and counts memory traffic in full passes over the state:

- **now** — every kernel is its own pass (full = 1, cx/swap = 0.5, cz/cp = 0.25);
- **in order** — the state is split into chunks of 2^c amplitudes; a maximal run of
  consecutive kernels that touch only qubits < c costs one pass (or less if the run
  touches less), every other kernel keeps its own cost;
- **reordered** — kernels on disjoint qubits commute, so ready local kernels are
  pulled into the current run before the next non-local one (an optimistic bound).

Arithmetic per amplitude is the same in all three. `blocked_passes` was checked on
five hand-computed sequences before use.

Chunk sizes on this CPU (i7-13650HX: 2 MiB L2 per P-core, 24 MiB shared L3; one
amplitude = 16 B): c = 16 → 1 MiB, c = 17 → 2 MiB (per-thread L2), c = 20 → 16 MiB (L3).

## Results (memory passes)

| circuit | n | kernels | local share at c=17 | passes now | c=14 in order / reordered | c=16 in order / reordered | c=17 in order / reordered | c=18 in order / reordered | c=20 in order / reordered |
|---|---|---|---|---|---|---|---|---|---|
| random-d20 | 20 | 60 | 72% | 53.5 | 39.2 / 35.2 | 28.8 / 24.8 | 26.5 / 22.8 | 21.2 / 19.2 | — (fits) |
| random-d20 | 22 | 238 | 60% | 198.8 | 166.5 / 161.5 | 138.0 / 129.0 | 119.8 / 112.2 | 101.2 / 97.2 | 66.8 / 66.0 |
| random-d20 | 24 | 177 | 50% | 149.5 | 125.2 / 123.8 | 116.8 / 113.2 | 109.8 / 106.2 | 100.5 / 98.2 | 80.5 / 78.0 |
| random-d20 | 26 | 153 | 46% | 134.0 | 119.8 / 114.8 | 109.8 / 104.8 | 105.8 / 100.8 | 97.0 / 92.0 | 81.5 / 74.5 |
| qft | 20 | 239 | 74% | 91.5 | 55.8 / 53.8 | 45.5 / 43.5 | 40.0 / 38.0 | 34.2 / 32.2 | — (fits) |
| qft | 22 | 285 | 62% | 106.2 | 71.0 / 69.0 | 60.8 / 58.8 | 55.2 / 53.2 | 49.5 / 47.5 | 37.2 / 35.2 |
| qft | 24 | 335 | 52% | 122.0 | 87.2 / 85.2 | 77.0 / 75.0 | 71.5 / 69.5 | 65.8 / 63.8 | 53.5 / 51.5 |
| qft | 26 | 389 | 45% | 138.8 | 104.0 / 102.5 | 94.2 / 92.2 | 88.8 / 86.8 | 83.0 / 81.0 | 70.8 / 68.8 |

## Reading

- **Large reduction, no arithmetic cost.** At n = 22, c = 17 removes 40 % of the
  passes for random circuits and 48 % for QFT; c = 16 removes 31 % / 43 %. Unlike
  three-qubit fusion (`three-qubit-fusion-model.md`), nothing gets more expensive to
  compute, so compute-bound runs (one thread, QFT) are not at risk.
- **In-order is enough.** Reordering independent kernels adds only about 5 %, so the
  implementation can keep the fuser's order.
- **Gains shrink with n.** With c fixed, fewer qubits are local as n grows (random:
  −40 % at n = 22, −21 % at n = 26). Remapping high qubits into local positions
  (qubit swaps between runs) is the known extension and should be modelled separately.

## Expected wall-clock effect (estimate, not a measurement)

From the measured defaults: n = 22 random runs at about 2.7 ms per out-of-cache pass
(543 ms / 198.8 passes) and n = 20 at about 1.3 ms per equivalent in-cache pass
(17.3 ms / 53.5 passes, scaled ×4). If memory traffic and in-cache compute overlap
fully, c = 17 gives ≈ 120 × 2.7 ≈ 330 ms; if they do not overlap at all, adding the
local work (≈ 60 % of the passes at ≈ 1.3 ms) gives ≈ 480 ms. Expect **10–40 %** at
n = 22 (Aer: 523 ms). Only a measurement settles it.

## Implementation sketch

Kernels already operate on any slice whose length is a multiple of 2^(h+1), so a run
of local kernels can be applied to each 2^c chunk in turn (sequential kernels, chunks
in parallel: 32 chunks at n = 22, c = 17; 64 at c = 16 for better balance across 20
threads). The fuser would queue kernels instead of applying them, cut the queue into
runs, and execute each run chunk-wise. Same arithmetic per amplitude, so the
thread-count and SIMD bitwise guarantees carry over; `kernel_equivalence.rs` would
gain blocking modes.
