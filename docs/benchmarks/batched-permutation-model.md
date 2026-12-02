# Batched permutation for qubit remapping: calibrated model and recommendation

**Recommendation: implement the safe in-place design** (issue #27). It is one
permutation pass per remap boundary, in place, parallel across independent groups of
chunks, without `unsafe` and without extra memory.

Against today's one swap kernel per moved qubit (`qubit-remapping.md`), the model
predicts **−15 to −41 %** wall clock at n = 22–24 on all cores. That range is a bound
that assumes the pass runs single-threaded. A fully parallel pass with `unsafe` would
give −24 to −48 %; keep that as a separate decision if the safe version measures near
its bound. Reject the out-of-place gather: it needs a second state-sized buffer
exactly where remapping matters (8 GiB extra at n = 29).

## Measured pass costs

`tools/pass_costs.py` repeats one gate 40 times with fusion off and subtracts an
empty circuit (milliseconds per pass, i7-13650HX):

| n | threads | h(top), blocking off | h(0), blocking off | h(0), in chunks | swap(top, 3) | swap(2, 3) |
|---|---|---|---|---|---|---|
| 22 | all | 2.52 | 2.97 | 1.02 | 2.23 | 2.35 |
| 22 | 1 | 4.32 | 9.59 | 8.96 | 3.43 | 9.05 |
| 24 | all | 12.00 | 12.07 | 3.52 | 10.67 | 10.98 |
| 24 | 1 | 17.46 | 38.25 | 35.92 | 14.58 | 37.29 |

- **A swap pass costs about 0.9 of a full pass, not 0.5.** The swap moves half the
  amplitudes, but in runs of 8 (128 B) between untouched runs. The memory system
  still streams most of the state, probably because of prefetching of neighbouring
  lines. So k swaps cost about 0.9·k passes, while a batched permutation moving the
  same k qubits costs about one pass. That is why batching gains more than the
  pass-count model (`qubit-remapping-model.md`) suggested.
- **An in-cache pass costs 2.5–3.4× less than an out-of-cache one** on all cores.
  On one thread the difference is gone: single-threaded runs are compute-bound, which
  confirms why remapping stays off there.
- **The `h(0)` single-thread rows are slow for an unrelated reason**: a qubit-0 kernel
  works on 1-amplitude blocks. This does not affect the all-core columns used below.

## Method

`tools/fusion_model.py --permutation` extends the remapping model (`remap_traffic`)
to report, for each design:

- the out-of-cache kernel passes P (a chunked run counts at most one);
- the in-cache work L (summed weights of the kernels that ran inside chunks);
- the size of each permutation, including the final restore.

Time is modelled as `T = α·P + β·L + permutation time`, with two sets of constants:

- **fitted:** α from the measured unblocked run (all passes out of cache), β from the
  blocked run;
- **direct:** α and β taken from the pass-cost table (`h(top)` and `h(0)` in chunks).

Both are first checked on the measured swap variant. The model's swap prediction
ranges from −14 % to +6 % with fitted constants and from +12 % to +20 % with direct
ones, so the two sets bracket the measurement. Every other design is reported as a
change from the same model's swap prediction, so most of each set's error cancels.

The designs are costed per permutation, for k moved qubits:

| design | cost | needs |
|---|---|---|
| swaps (today) | k × swap pass | nothing |
| in-place | 1 parallel pass | `unsafe`: pairs of amplitudes are scattered, so threads cannot be given disjoint slices |
| safe in-place | ≤ 1 single-threaded pass (bound) | nothing: parallel across groups of 2^k chunks, of which there are 2^(n−c−k), often fewer than threads |
| gather | 1.5 passes (read source, read-for-ownership and write target) | a second state-sized buffer |

The batched designs decide with the batched cost rule (1 − 2^−k passes). The swap
variant keeps the implementation's rule (0.5 per swap).

## Results (ms; all cores; chunk c = 16)

| circuit | n | constants | α / β (ms) | swaps (vs measured) | in-place | safe in-place | gather |
|---|---|---|---|---|---|---|---|
| random-d20 | 22 | fitted | 3.08 / 0.39 | 306 (−13 %) | 161 (−47 %) | 188 (−39 %) | 180 (−41 %) |
| random-d20 | 22 | direct | 2.52 / 1.02 | 423 (+20 %) | 278 (−34 %) | 305 (−28 %) | 297 (−30 %) |
| random-d20 | 24 | fitted | 12.69 / 2.55 | 1314 (+6 %) | 702 (−47 %) | 773 (−41 %) | 780 (−41 %) |
| random-d20 | 24 | direct | 12.00 / 3.52 | 1450 (+17 %) | 838 (−42 %) | 909 (−37 %) | 916 (−37 %) |
| qft | 22 | fitted | 3.49 / 0.49 | 174 (−8 %) | 115 (−34 %) | 135 (−23 %) | 129 (−26 %) |
| qft | 22 | direct | 2.52 / 1.02 | 213 (+13 %) | 161 (−24 %) | 181 (−15 %) | 175 (−18 %) |
| qft | 24 | fitted | 16.49 / 0.26 | 845 (−14 %) | 439 (−48 %) | 515 (−39 %) | 523 (−38 %) |
| qft | 24 | direct | 12.00 / 3.52 | 1090 (+12 %) | 766 (−30 %) | 843 (−23 %) | 850 (−22 %) |

Measured swap times: random 353 / 1238 ms, QFT 188 / 978 ms (n = 22 / 24).

## Reading

- **Batching is worth it.** Every batched design beats swaps in both constant sets:
  −24 to −48 % in place, −15 to −41 % for the safe bound, and −18 to −41 % for gather.
  Random circuits gain more than QFT, because they move more qubits per permutation.
- **Safe in-place is close to gather and needs no memory.** Its column is a
  pessimistic bound (one thread), so the real result should sit between it and the
  in-place column.
- **`unsafe` buys at most another 5–15 points.** That is worth a decision only if the
  safe version measures near its bound.
- **The fitted β is unstable (0.26–2.55 ms) and lower than the measured in-cache pass.**
  It absorbs whatever the pass weights miss, such as cx and cp passes costing more than
  their nominal 0.5 and 0.25. This is why the direct constants are reported beside it.
  The conclusion holds under both.
- **The implementation's swap decision rule is optimistic.** It assumes 0.5 per swap
  against a measured ~0.9, so it may remap where that does not pay. With a batched
  pass the rule (1 − 2^−k ≈ 1) matches the measured cost.

## Implementation sketch (safe in-place)

- Cut the state into chunks of 2^c amplitudes (`chunks_mut`). Group them by the
  chunk-index bits that are not among the k high qubits being exchanged. Each group
  holds 2^k chunks, indexed by the pattern of those high bits.
- Within a group, the element at low index L of chunk a moves to chunk b, where b is
  the k low bits of L at the exchanged positions. Its new low index is L with those
  bits replaced by a. Chunk pairs (a, b) exchange disjoint element sets, and a = b is
  the identity. `split_at_mut` gives both chunks of a pair without `unsafe`.
- Parallelism comes from `par_iter` over groups, plus independent sub-blocks of each
  chunk above the highest exchanged low bit (2^(c−1−l_max) of them). Preferring low
  local slots for victims raises that factor and is worth measuring.
- Results stay bitwise identical: a permutation moves amplitudes exactly, as swaps
  do. The existing remapping tests apply unchanged, plus a unit test that the
  batched pass equals the same swaps.
