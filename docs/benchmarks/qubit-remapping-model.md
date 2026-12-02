# Qubit remapping for cache blocking: cost model and recommendation

**Recommendation: implement** (issue #23), with batched permutations, a greedy
window rule and the identity map restored before any measurement, reset or
reduction. The model removes 63–84 % of the memory passes left by blocking at
n = 22–28 for the default chunk (c = 16); the expected wall-clock gain is smaller,
roughly 30–55 % at n = 22, because the work that becomes cache-resident still has to be
computed. Only a measurement settles it.

## Method

`tools/fusion_model.py --remap` takes the kernel sequence the current fuser emits for
the benchmark circuits (random depth-20 and QFT, transpiled to Q-Core's basis) and
counts memory passes as in `cache-blocking-model.md` (full = 1, cx/swap = 0.5,
cz/cp = 0.25; a run of consecutive local kernels costs at most one pass):

- **blocked** — today's in-order blocking: kernels on qubits ≥ c keep their own pass;
- **swaps** — a logical → physical qubit map. When a kernel touches a qubit mapped at
  or above c, the *window* starting there is the longest stretch of kernels touching
  at most c distinct qubits. The window either runs as plain blocking under the
  current map, or is preceded by a permutation that maps all its qubits below c so
  it becomes one run — whichever is cheaper. The permutation is one swap kernel
  (0.5 passes) per moved qubit;
- **batched** — the same, but the swaps at one boundary form a single permutation
  pass that moves only the amplitudes whose index changes (1 − 2^−k passes for k
  moved qubits).

Evicted qubits are the local ones whose next use is farthest (Belady). Both remap
variants restore the identity map at the end, which they pay for. Arithmetic is the
same in all three. `remap_passes` was checked on four hand-computed sequences
(`check_remap`, run before every model run).

## Results (memory passes)

| circuit | n | passes now | c=14: blocked / swaps / batched | c=16: blocked / swaps / batched | c=18: blocked / swaps / batched | permutations at c=16 |
|---|---|---|---|---|---|---|
| random-d20 | 20 | 53.5 | 39.2 / 16.0 / 9.6 | 28.8 / 9.5 / 7.3 | 21.2 / 5.5 / 5.0 | 3 (7 qubits) |
| random-d20 | 22 | 198.8 | 166.5 / 78.0 / 37.6 | 138.0 / 56.0 / 29.6 | 101.2 / 41.0 / 27.0 | 14 (76 qubits) |
| random-d20 | 24 | 149.5 | 125.2 / 58.0 / 28.7 | 116.8 / 49.0 / 25.4 | 100.5 / 34.5 / 19.6 | 12 (64 qubits) |
| random-d20 | 26 | 134.0 | 119.8 / 54.0 / 23.6 | 109.8 / 42.5 / 19.8 | 97.0 / 30.5 / 15.6 | 9 (55 qubits) |
| random-d20 | 28 | 161.2 | 153.2 / 82.5 / 29.9 | 147.5 / 65.5 / 24.0 | 139.2 / 54.0 / 21.9 | 11 (95 qubits) |
| qft | 20 | 91.5 | 55.8 / 29.5 / 21.4 | 45.5 / 18.5 / 14.3 | 34.2 / 9.0 / 8.0 | 7 (22 qubits) |
| qft | 22 | 106.2 | 71.0 / 42.2 / 27.9 | 60.8 / 31.0 / 19.9 | 49.5 / 18.0 / 13.8 | 10 (44 qubits) |
| qft | 24 | 122.0 | 87.2 / 55.5 / 35.9 | 77.0 / 43.8 / 27.4 | 65.8 / 33.0 / 19.9 | 13 (72 qubits) |
| qft | 26 | 138.8 | 104.0 / 69.2 / 43.9 | 94.2 / 58.5 / 34.0 | 83.0 / 48.2 / 25.9 | 17 (116 qubits) |
| qft | 28 | 156.5 | 121.8 / 85.0 / 51.9 | 112.5 / 72.8 / 42.0 | 101.2 / 62.2 / 33.5 | 21 (165 qubits) |

## Reading

- **Remapping removes the gain's decay with n.** At c = 16, blocking alone leaves
  138 → 148 passes for random circuits from n = 22 to 28; remapping (batched) keeps
  them at 20–30, i.e. −78 % to −84 % against blocking. QFT drops by 63–67 %.
- **Batching matters.** One swap kernel per moved qubit costs up to 2.8× the
  batched permutation (about 2× typically); at c = 16 and n ≥ 22 unbatched swaps
  give up 20–30 points of the reduction.
- **Permutations are rare and large.** At c = 16 the greedy rule permutes 3–21 times
  per circuit, moving 3–9 qubits each time, so the extra traffic is a handful of
  passes against hundreds of kernels.
- **Model limits.** Permutations are costed like kernel passes, although they are
  strided gathers and may run slower per byte; the windows use a lookahead over the
  whole kernel sequence, which the simulator would have to buffer (it already holds
  the circuit, and must cut windows at measure and reset).

## Expected wall-clock effect (estimate, not a measurement)

The blocking measurement (`cache-blocking.md`) showed the model's −31–48 % passes
turning into −18 to −39 % time: local kernels still cost their arithmetic in cache.
Remapping moves almost all remaining work into cache, so the floor is compute. From
the chunk sweep, n = 20 runs fit in L3 at about 0.3 ms (random) and 0.22 ms (QFT) per
in-cache pass on all cores, i.e. about 1.2 / 0.9 ms at n = 22. With about 2.7 ms per
out-of-cache pass at n = 22:

| n = 22, all cores | now (blocking, measured) | remapped, full overlap | remapped, no overlap |
|---|---|---|---|
| random-d20 | 473 ms | ≈ 240 ms (199 × 1.2) | ≈ 320 ms (+ 29.6 × 2.7) |
| qft | 214 ms | ≈ 95 ms (106 × 0.9) | ≈ 150 ms (+ 19.9 × 2.7) |

So roughly **−30 to −50 %** for random circuits and **−30 to −55 %** for QFT at
n = 22, growing with n because blocking alone fades there.

## Implementation constraints

- **Determinism.** Results must not depend on the chunk size, and the chunk size
  changes which permutations happen. Kernels then must do the same arithmetic per
  amplitude under any map: a 4×4 kernel whose two qubits swap physical order must
  still sum its terms in logical order. Reductions (probabilities, expectation
  values, sampling) and measurement/reset run only on the identity map, so the map is
  restored before them, as modelled. `kernel_equivalence.rs` would compare remapped
  runs bitwise against unblocked ones for several chunk sizes, including ones that
  force many permutations.
- **Permutation kernel.** One in-place pass exchanging k high bits with k low bits:
  amplitude pairs (cycles of length 2) whose index differs, applied block-wise so
  `rayon` can split it without `unsafe`.
- **Window rule.** Greedy, per boundary, with the cost rule above; Belady eviction
  needs the next use of each qubit, which a single backwards scan over the buffered
  kernel sequence provides.
