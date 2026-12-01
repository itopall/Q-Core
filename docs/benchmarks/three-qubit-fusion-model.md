# Three-qubit block fusion: cost model and decision

**Decision: not implemented** (issue #17). Two-qubit block fusion stays the limit.

Before writing kernel code, `tools/fusion_model.py` replayed the fuser's rules on the
benchmark circuits (`tools/bench_vs_aer.py` families, transpiled to Q-Core's basis)
and counted, per kernel application, the share of the state touched (memory, in full
passes) and complex multiplies per amplitude (arith). The three-qubit variant grows a
two-qubit block by a third qubit and, per block, takes the cheaper of one dense 8×8
pass or a replay through the current two-qubit rules — an optimistic bound.

| circuit | n | model | kernels | memory (passes) | arith (cmul/amp) |
|---|---|---|---|---|---|
| random-d20 | 18 | 2q (current) | 189 | 154.5 | 448.2 |
| random-d20 | 18 | 3q, memory-first | 106 | 104.5 | 620.2 |
| random-d20 | 18 | 3q, arith-first | 191 | 159.0 | 498.2 |
| random-d20 | 20 | 2q (current) | 60 | 53.5 | 154.8 |
| random-d20 | 20 | 3q, memory-first | 36 | 35.2 | 171.2 |
| random-d20 | 20 | 3q, arith-first | 42 | 39.5 | 165.2 |
| random-d20 | 22 | 2q (current) | 238 | 198.8 | 614.2 |
| random-d20 | 22 | 3q, memory-first | 146 | 142.8 | 812.2 |
| random-d20 | 22 | 3q, arith-first | 254 | 214.2 | 679.2 |
| qft | 18 | 2q (current) | 197 | 77.8 | 108.2 |
| qft | 18 | 3q, memory-first | 137 | 59.5 | 244.5 |
| qft | 18 | 3q, arith-first | 190 | 73.0 | 105.5 |
| qft | 20 | 2q (current) | 239 | 91.5 | 125.5 |
| qft | 20 | 3q, memory-first | 172 | 71.5 | 280.0 |
| qft | 20 | 3q, arith-first | 232 | 86.8 | 122.8 |
| qft | 22 | 2q (current) | 285 | 106.2 | 143.8 |
| qft | 22 | 3q, memory-first | 211 | 84.5 | 316.5 |
| qft | 22 | 3q, arith-first | 278 | 101.5 | 141.0 |

## Reading

- **It is a trade, not a gain.** Memory-first three-qubit fusion removes 20–35 % of the
  passes but adds 30 % (random) to 120 % (QFT) arithmetic per amplitude. An
  arithmetic-first rule finds almost nothing to fuse.
- **Where it could help:** only where the simulator is memory-bound — registers that
  do not fit in cache (n ≥ 21–22) on all cores. For random depth-20 circuits at
  n = 22 that bounds the gain at roughly 25 % (543 ms → ~400 ms in
  `block-fusion-simd.md`), and only if memory traffic were the sole cost.
- **Where it would hurt:** compute-bound runs — one thread, cache-resident registers,
  and QFT, whose arithmetic more than doubles. Two-qubit fusion showed the same
  failure mode (QFT 2× slower) until its cost rule was added.
- **Cost of doing it:** an eight-slice kernel, a three-qubit block that can be split
  back into two-qubit work, and a regime threshold — for an expected gain confined to
  one regime.

## Limits of the model

Weights are rough (no timings); diagonal blocks are costed as dense; replay costs
count trailing single-qubit work immediately, whereas the real fuser can keep fusing
it. The model ranks options; it does not predict milliseconds.

## Next candidate

Cache blocking — applying consecutive gates on low qubits to cache-sized chunks of the
state — reduces memory passes without adding arithmetic, which targets the same
memory-bound regime without the compute penalty. It should be modelled the same way
before any implementation.
