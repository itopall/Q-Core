# Batched permutation pass: measurements

Issue #29, following the model in `batched-permutation-model.md` (#27). Qubit
remapping now moves the qubits of each remap boundary with one permutation pass
(`kernels::apply_bit_exchange`) instead of one swap kernel per qubit.

## What was built

- **`apply_bit_exchange(amps, pairs, parallel)`** exchanges k high index bits with k
  low ones in one in-place pass. It works as follows:
  - The state is cut into blocks of 2^b amplitudes, with b above every low bit,
    at least 12, and at most the lowest high bit.
  - Blocks whose indices differ only in the high bits form a group of 2^k blocks.
    A group exchanges amplitudes only among itself.
  - Groups go to threads, and `split_at_mut` gives the two blocks of each swapped
    pair, so the pass needs no `unsafe` and no second buffer.
- **Remapping** (`blocking.rs`) uses it at every boundary and for the final restore.
  - The decision rule costs a permutation at 1 − 2^−k passes per pass.
  - Before each pass, the exchanged low qubits are moved with local swaps into
    positions 12 − k … 11, just below the 2^12 block. Those swaps join the current
    chunked run and cost no extra pass.
  - At most 7 pairs go into one pass.
- **The restore** uses one batched pass to send high qubits home. Swaps are used only
  for qubits still misplaced within the low or within the high positions.

Results stay bitwise identical: amplitudes only move.

- **Unit tests:**
  - the batched pass equals the same swaps one by one (1–5 pairs, low bits below, at
    and above the 2^12 block);
  - remapping stays bitwise identical with a forced split exchange (8 pairs → 7 + 1).
- **Integration tests:** the existing remapping tests in `kernel_equivalence.rs`
  pass unchanged.
- **Deliberate mutations** each fail a test:
  - a wrong target offset in the exchange;
  - no restore;
  - relabelling all pairs after each split pass (caught only by the split test).

## Getting the pass fast (n = 24, 20 threads; one full kernel pass = 11.8 ms; swap(top, 3) = 9.8 ms)

The first version exchanged the low qubits wherever they sat. QFT then ran *slower*
than with swaps at n = 26 (+10 % against blocking alone, where swaps gave −23 %). Two
fixes followed, each measured with a timing test (not committed).

**Where the low positions sit.** Exchanged low positions near the top of the 2^16
chunk left few groups (2^(n−b−k): about 4 at n = 26), so threads sat idle. Positions
0 … k−1 gave many groups but scattered every write, since consecutive amplitudes then
belong to different blocks. Positions just below the 2^12 block give both many groups
and contiguous runs. For k = 4:

| low positions | ms |
|---|---|
| 0 … 3 | 16.9 |
| 12 … 15 | 13.2 |
| 8 … 11 | 11.6 |

**How many pairs per pass**, with low positions just below 2^12:

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| ms | 6.0 | 9.0 | 10.5 | 11.6 | 12.0 | 12.9 | 14.7 | 21.9 | 41.4 | 74.0 |
| full passes | 0.51 | 0.76 | 0.89 | 0.98 | 1.02 | 1.10 | 1.24 | 1.86 | 3.5 | 6.3 |

Up to 7 pairs, the cost follows the share of amplitudes moved (1 − 2^−k), which is
the model's assumption. Beyond that, each group's 2^k blocks outgrow the caches, so
larger exchanges are split into passes of at most 7 pairs. Every batched pass beats
the same number of swaps (0.83 passes each).

## Measurements

i7-13650HX, all cores, Python bindings built with `maturin develop --release`,
`qcore.expectation(circuit, I…I)`, defaults otherwise. Median of 9 runs at n = 22,
5 at n = 24 and 3 at n = 26. Circuits are random depth-20 and QFT, as in
`qubit-remapping.md`.

The same script ran back to back on two builds: `main` (swap remapping) and this
branch. The remap-off column runs identical code in both, and agreed within 3 %
between the two runs.

| circuit | n | remap off (ms) | swaps (ms) | batched (ms) | batched vs off | batched vs swaps |
|---|---|---|---|---|---|---|
| random-d20 | 22 | 436.9 | 334.0 | 240.7 | −45 % | −28 % |
| random-d20 | 24 | 1473.1 | 1172.6 | 749.3 | −49 % | −36 % |
| random-d20 | 26 | 5949.0 | 4340.0 | 2686.5 | −55 % | −38 % |
| qft | 22 | 209.5 | 177.2 | 142.6 | −32 % | −20 % |
| qft | 24 | 1300.1 | 1019.3 | 800.9 | −38 % | −21 % |
| qft | 26 | 6164.6 | 4857.6 | 3756.3 | −39 % | −23 % |

The remap-off and batched columns come from the branch build; the swaps column comes
from the `main` build.

## Reading

- **Matches the model, at the fully parallel end.** The model put the safe design at
  −15 to −41 % against swaps (single-thread bound) and a fully parallel `unsafe` pass
  at −24 to −48 %. The measured −20 to −38 % sits near the parallel end, so `unsafe`
  has little left to gain and stays out.
- **Random circuits gain more than QFT** because they move more qubits per
  permutation, which is where swaps were most expensive.
- **Not re-measured here:**
  - The 22-qubit threshold, which was set with swap passes. Cheaper permutations may
    make remapping pay at 21 qubits.
  - Single-threaded runs, which never remap and are unchanged.
