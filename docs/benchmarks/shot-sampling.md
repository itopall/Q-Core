# Shot sampling: measurements

Issue #33. Before this change, `qcore_rt::run` re-simulated the whole circuit for
every shot. Now, when every measurement is terminal (no reset, no op on a qubit
after it is measured), `StateVectorBackend::run_shots` simulates the unitary part
once and draws one basis state per shot from it:

- `StateVector::sample` takes one RNG draw per shot. It sorts the draws and makes one
  sequential sweep over the probabilities, so it needs no 2^n table.
- The measured bits are then written into the clbits in op order.

Circuits with mid-circuit measurement or reset keep the per-shot path.

## Measurements

i7-13650HX, all cores, Python bindings built with `maturin develop --release`,
`qcore.run(circuit, shots, seed=1)` on `measure_all` circuits. Times are the median
of 3 runs (1 run at n = 22). Circuits are random depth-20 and QFT, transpiled to
Q-Core's basis, exported through OpenQASM 3. The per-shot column is `main` before
this change, built from a clean copy; both builds ran in the same session.

| circuit | n | shots | per shot (ms) | sampled (ms) | speedup |
|---|---|---|---|---|---|
| random-d20 | 16 | 1000 | 11567.2 | 6.4 | ≈ 1800× |
| random-d20 | 20 | 1000 | 83230.8 | 21.0 | ≈ 4000× |
| random-d20 | 22 | 100 | 55129.4 | 262.4 | ≈ 210× |
| qft | 16 | 1000 | 7858.5 | 3.2 | ≈ 2500× |
| qft | 20 | 1000 | 80323.3 | 21.1 | ≈ 3800× |
| qft | 22 | 100 | 47769.9 | 154.6 | ≈ 310× |

The sampled time is about one simulation plus a sort of the draws, so the speedup
grows with the shot count. On the per-shot path, a shot at n = 22 costs about
0.5 s, roughly twice an unmeasured simulation: the 22 measurements each make
sequential passes to find a probability and collapse the state.

## Correctness checks

- **Distribution:** sampled counts over 40 000 shots of a 4-qubit circuit agree with
  the exact probabilities within 5σ for every outcome, and outcomes with
  probability 0 never appear (`StateVector::sample` has the same check on its own).
- **Per-shot fallback:** a gate after a measurement, or a reset, keeps the per-shot
  path. The outcomes prove it: sampling the final state would read different bits.
- **Clbit mapping:** measurements write their qubit's bit into their clbit in op
  order; a repeated measurement overwrites; unmeasured clbits stay 0.
- **RNG use:** exactly one draw per shot, and the same seed gives the same shots.
- **Unchanged edge cases:** 0 shots and the backend's qubit limit behave as shot by
  shot.

Three deliberate mutations each fail a test:

- dropping the "touched after measurement" check;
- reading the clbit's index instead of the qubit's;
- two draws per shot.

The existing runtime, QASM and Python tests that run seeded shots pass unchanged.
They check distributions, not exact counts.
