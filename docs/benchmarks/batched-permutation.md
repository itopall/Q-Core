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
- **Not measured here:** single-threaded runs. They never remap, so they are
  unchanged.

## Threshold re-measured (issue #31)

The 22-qubit default (`SimOptions::remap_min_qubits`) was set with swap passes
(`qubit-remapping.md`). It was re-measured with the batched pass.

The Python bindings only switch remapping on or off at the default threshold, so the
measurement used a small Rust program outside the repository:

- It depends on `qcore-qasm` and `qcore-sim` by path and is built with `--release`.
- It parses the same Qiskit-exported circuits (random depth-20 and QFT, transpiled
  to Q-Core's basis).
- It times `StateVector::from_circuit_with` with `remap_min_qubits` set to 0 and to
  `usize::MAX`, all other options at their defaults, on all cores.
- The two settings alternate run by run, so drift hits both. Medians are over 41 runs
  for n ≤ 21 and 15 runs above.

Two full runs, in ms:

| circuit | n | off, run 1 | on, run 1 | change | off, run 2 | on, run 2 | change |
|---|---|---|---|---|---|---|---|
| random-d20 | 18 | 12.5 | 17.0 | +36 % | 11.7 | 17.0 | +45 % |
| random-d20 | 19 | 12.7 | 15.6 | +23 % | 13.2 | 16.4 | +24 % |
| random-d20 | 20 | 12.9 | 16.7 | +29 % | 12.9 | 16.6 | +28 % |
| random-d20 | 21 | 41.4 | 41.8 | +1 % | 40.1 | 41.7 | +4 % |
| random-d20 | 22 | 445.3 | 231.8 | −48 % | 443.0 | 233.3 | −47 % |
| random-d20 | 23 | 835.7 | 398.4 | −52 % | 807.7 | 398.4 | −51 % |
| qft | 18 | 8.1 | 11.0 | +35 % | 5.6 | 9.4 | +68 % |
| qft | 19 | 12.5 | 15.8 | +27 % | 9.8 | 14.2 | +44 % |
| qft | 20 | 18.6 | 23.1 | +24 % | 19.5 | 26.3 | +35 % |
| qft | 21 | 62.7 | 60.7 | −3 % | 60.2 | 62.9 | +5 % |
| qft | 22 | 210.5 | 141.6 | −33 % | 201.6 | 138.0 | −32 % |
| qft | 23 | 542.5 | 322.3 | −41 % | 511.8 | 303.4 | −41 % |

**The threshold stays at 22.**

- **Up to n = 20**, the state (≤ 16 MiB) fits in L3, and remapping loses 23–68 %:
  more than with swaps, because more permutations now pass the cost rule.
- **At n = 21** (32 MiB) it breaks even: −3 to +5 %.
- **From n = 22** (64 MiB) it gains 32–52 %.

The step from n = 21 to 22 is where the state stops fitting in cache. Off-time jumps
from 40–63 ms to 200–450 ms there, so the threshold follows the cache size rather
than the permutation cost. On a CPU with a larger L3 it would move up.
