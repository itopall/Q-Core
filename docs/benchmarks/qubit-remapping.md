# Qubit remapping: measurements

> Superseded in part by `batched-permutation.md` (#29): the swap kernels described
> here were replaced by one batched permutation pass per remap boundary.

Issue #25, following the model in `qubit-remapping-model.md` (#23). Remapping is on
by default from 22 qubits (`SimOptions::remap_min_qubits`), on the parallel path only.

## What was built

A logical → physical qubit map on top of cache blocking (`qcore-sim/src/blocking.rs`,
`apply_remapped`):

- With remapping, kernels are queued until a measurement, a reset or the end of the
  circuit.
- At each kernel that touches a qubit mapped at or above the chunk, the window is the
  longest stretch of kernels touching at most `c` qubits.
- If swapping the window's high qubits below `c` and running the window as one
  chunked run costs fewer passes than plain blocking, the swaps happen. The evicted
  local qubits are those used again last. This is the model's rule, with swaps costed
  at 0.5 passes each.
- The permutation uses the existing swap kernel: one pass per moved qubit. This is
  the model's "swaps" variant, not the batched pass: in place and parallel, a batched
  pass needs `unsafe` or a scratch buffer as large as the state.
- The identity map is restored before every measurement, reset and the end.

Results are bitwise identical with and without remapping, for every chunk size and
thread count. Swaps move amplitudes exactly. A 4×4 kernel whose qubits change physical
order still sums its terms in logical order (`kernels::for_each_quad_ordered`).

`tests/kernel_equivalence.rs` checks this bitwise:

- remapped vs unblocked runs;
- 1 vs 4 threads;
- shots with mid-circuit measurements and resets on a register that forces remapping.

`blocking::tests` checks a kernel sequence that must swap. Each check was confirmed
to fail on two deliberate mutations: the 4×4 order kept physical, and the map not
restored.

## Measurements

i7-13650HX (20 threads, 2 MiB L2 per P-core, 24 MiB L3); Python bindings built with
`maturin develop --release`; `qcore.expectation(circuit, I…I)`; defaults otherwise
(fusion, SIMD, blocking with 2^16 chunks). Circuits are random depth-20 and QFT,
transpiled to Q-Core's basis, as in `cache-blocking.md`.

### Remap off vs on, n ≥ 22 (median of 5 runs at n = 22, 3 above)

| circuit | n | threads | blocking (ms) | blocking + remap (ms) | change |
|---|---|---|---|---|---|
| random-d20 | 22 | all | 466.3 | 352.8 | −24 % |
| random-d20 | 24 | all | 1652.5 | 1238.3 | −25 % |
| random-d20 | 26 | all | 6383.3 | 4519.0 | −29 % |
| qft | 22 | all | 243.6 | 188.3 | −23 % |
| qft | 24 | all | 1286.7 | 977.5 | −24 % |
| qft | 26 | all | 6152.8 | 4850.3 | −21 % |

The model predicted 30–55 % at n = 22 for batched permutations; the swap variant it
modelled at about half the pass reduction, and the measured 21–29 % fits that.

### Single thread

A first version also remapped single-threaded runs. At n = 22 it measured:

- random-d20: 1228.7 → 1528.6 ms (+24 %);
- qft: 579.2 → 556.4 ms (−4 %).

A single core is compute-bound, so swap passes add work without relieving memory
bandwidth. Remapping is therefore limited to the parallel path.

### Threshold: small registers, all cores (median of 21 runs)

| circuit | n | blocking (ms) | blocking + remap (ms) | change |
|---|---|---|---|---|
| random-d20 | 18 | 12.0 | 11.9 | −0 % |
| random-d20 | 19 | 13.8 | 17.5 | +27 % |
| random-d20 | 20 | 17.6 | 18.3 | +4 % |
| random-d20 | 21 | 43.8 | 48.0 | +10 % |
| random-d20 | 22 | 479.9 | 346.5 | −28 % |
| qft | 18 | 6.0 | 5.6 | −8 % |
| qft | 19 | 10.8 | 12.0 | +11 % |
| qft | 20 | 19.4 | 19.6 | +1 % |
| qft | 21 | 76.1 | 61.2 | −20 % |
| qft | 22 | 230.5 | 181.3 | −21 % |

Up to n = 20 the state (≤ 16 MiB) fits in L3, and remapping only adds swaps. n = 21
(32 MiB) is mixed. From n = 22 (64 MiB) it wins consistently. Hence
`remap_min_qubits = 22`. This is a property of this CPU's L3; a larger cache would
move it up.

### Defaults after the threshold (median of 9 runs, all cores)

| circuit | n | remap=False (ms) | defaults (ms) | change |
|---|---|---|---|---|
| random-d20 | 20 | 22.0 | 21.6 | −2 % (same code path) |
| random-d20 | 22 | 460.7 | 337.1 | −27 % |
| qft | 20 | 21.5 | 19.1 | −11 % (same code path) |
| qft | 22 | 221.3 | 179.8 | −19 % |

At n = 20 both settings run identical code, so the ±10 % there is run-to-run noise.
That is also the noise level to keep in mind for the small-n rows above.

## Follow-ups

- Batched permutation pass: the model gives it about twice the pass reduction of
  swaps. It needs either a design decision allowing `unsafe` in one more place, or a
  scratch buffer of the state's size.
- The threshold and chunk size are tuned on one CPU.
