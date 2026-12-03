# Branch sharing for mid-circuit measurement and reset (#100)

## Problem

Up to 0.3.0, `run_shots` ran a circuit with a mid-circuit measurement or reset
from scratch for every shot on the state-vector and stabilizer backends. The
density matrix ran the ops before the first measurement once and everything after
it per shot.

## Design: an outcome tree

Without gate-error draws, the ops between two measurements are deterministic and
each measurement draws once, so a shot is a walk down a binary tree
(`crates/qcore-sim/src/branch.rs`):

- A **walker** is a state plus a cursor into the circuit: the next op and the fused
  work still pending. `advance` runs up to the next measurement (or state-vector
  reset), computes its outcome probabilities and stops; `resolve` applies an
  outcome. The per-shot path (`run_ops`) is the same cursor with a draw at every
  stop, so both paths apply the same kernels in the same order.
- A **node** holds the probabilities at one stop, its two children and, when the
  segment leading to it ran any op and the budget allows, a copy of the walker.
- Per shot, the generator is drawn exactly as on the per-shot path (one draw per
  random outcome, `r · (p0 + p1) < p1`; deterministic stabilizer outcomes draw
  nothing; then the readout errors). The shot follows existing nodes; where its path
  leaves the tree it copies the deepest stored walker on its path, replays the
  outcomes below it and extends the tree.
- **Memory:** stored walkers and nodes share 1 GiB per call. A node that does not
  fit is not created and the shot runs on alone; a walker that does not fit is not
  stored and later shots replay from a shallower one. The budget changes speed only.

The bits per seed are therefore identical to 0.3.0, shot by shot. Binomial shot
splitting (draw how many shots take each branch) was considered and rejected by
the owner: it needs fewer draws but changes counts per seed and the shot order.

Not covered: gate-error trajectories on the state vector and stabilizer (Pauli
errors are drawn per shot before the run, Kraus errors during it, so the states
differ per shot) and MPS (its truncation report would need the tail of every leaf).

## Measurements

i7-13650HX (20 threads), `SimOptions::default()`,
`cargo run --release -p qcore-sim --example branch_bench`. Each cell is the median
of 3 runs of `run_shots` with seed 1. The 0.3.0 column is `f797a5d` built from a
clean copy with the same example; both builds ran one after the other on an idle
machine. "Same bits" compares a digest of every shot's bits between the builds.

Families (see the example): `teleport` is a depth-20 random layer, two qubits
measured mid-circuit and used again, then all measured; `meas-reset` is a depth-20
random layer, then rounds of rotate, entangle, measure and reset on qubit 0;
`syndrome` is a repetition code in a GHZ state with rounds of parity checks,
measure and reset, then the data measured.

| backend | family | size | shots | 0.3.0 (ms) | now (ms) | speedup | same bits |
|---|---|---|---:|---:|---:|---:|---|
| statevector | teleport | n=12 | 1000 | 1713.9 | 53.1 | 32.3× | yes |
| statevector | teleport | n=16 | 1000 | 14936.0 | 1516.3 | 9.9× | yes |
| statevector | teleport | n=20 | 100 | 17934.7 | 3131.4 | 5.7× | yes |
| statevector | meas-reset | n=12, rounds=4 | 1000 | 1808.5 | 62.8 | 28.8× | yes |
| statevector | meas-reset | n=16, rounds=4 | 1000 | 16475.9 | 1690.2 | 9.7× | yes |
| statevector | meas-reset | n=16, rounds=10 | 1000 | 19452.4 | 2431.3 | 8.0× | yes |
| statevector | meas-reset | n=20, rounds=4 | 100 | 18612.9 | 3865.7 | 4.8× | yes |
| statevector | syndrome | d=5 (n=9), rounds=5 | 1000 | 61.8 | 0.5 | 123.6× | yes |
| statevector | syndrome | d=8 (n=15), rounds=5 | 1000 | 6761.0 | 5.4 | 1252.0× | yes |
| statevector | syndrome | d=10 (n=19), rounds=3 | 100 | 7869.6 | 67.2 | 117.1× | yes |
| stabilizer | syndrome | d=25 (n=49), rounds=10 | 1000 | 107.7 | 2.4 | 44.9× | yes |
| stabilizer | syndrome | d=100 (n=199), rounds=10 | 1000 | 1641.9 | 10.6 | 154.9× | yes |
| stabilizer | syndrome | d=500 (n=999), rounds=5 | 100 | 2452.8 | 35.0 | 70.1× | yes |
| density_matrix | teleport | n=6 | 1000 | 80.0 | 5.1 | 15.7× | yes |
| density_matrix | teleport | n=9 | 1000 | 1426.1 | 557.7 | 2.6× | yes |
| density_matrix | meas-reset | n=6, rounds=4 | 1000 | 200.5 | 8.7 | 23.0× | yes |
| density_matrix | meas-reset | n=9, rounds=4 | 1000 | 3131.1 | 687.8 | 4.6× | yes |

- **Syndrome circuits** have deterministic syndromes without noise, so the tree has
  one path until the final data measurement: the gates run once per call instead
  of once per shot.
- **Random mid-circuit outcomes** (`teleport`, `meas-reset`) still reach the final
  `measure_all` on a new branch in most shots: each random measurement there costs
  a probability pass and a projection pass the first time a branch reaches it, plus
  a copy of the stored state. At n = 20 a shot still costs 31–39 ms (0.3.0:
  179–186 ms); by pass count that tail should be most of it (not profiled).
  Sampling such a tail at once, as the terminal-measurement path does, would change
  the draws per seed.
- **Density matrix:** 0.3.0 already shared the ops before the first measurement, so
  the gain is the work after it; at n = 9 the 4^n passes of the final measurements
  dominate.

## Correctness checks

- `crates/qcore-sim/tests/branch_sharing.rs` pins a digest of every shot's bits
  from 0.3.0 for 28 cases (three families; state vector and density matrix with
  default and plain options, noiseless, with readout errors, or with Kraus and
  Pauli channels; stabilizer with and without readout errors), two seeds each.
- `branch.rs` unit tests compare the tree with the per-shot path on 60 random
  circuits per backend (16 on the density matrix) with measurements and resets
  anywhere, under four budgets: nothing fits, one state, a tight tree with replays,
  and the default.
- Mutations: replaying a path's outcomes in the wrong order fails the unit tests;
  applying a reset's X on the wrong outcome (shared by both paths) fails the pinned
  digests.
