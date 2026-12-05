# Automatic backend choice: measured thresholds (#69)

Issue #69 proposes an opt-in `method="auto"` that picks the stabilizer, state-vector
or MPS backend from the circuit and the noise model. It left three questions open:
the bond-dimension threshold `χ_auto` (proposed 64) and the n ≤ 20 state-vector
cut-over, how Kraus noise should count, and whether `Session(method="auto")` makes
sense. This note answers them with measurements.

## Method

- `cargo run --release -p qcore-sim --example auto_bench [cutover|chi|probe]`. As in
  `mps_bench` (`mps-backend.md`, `mps-speedup.md`): median of 3 runs after a
  warm-up, state vector with default options (all cores), MPS sequential with default
  options (threshold 1e-16, fusion on). Same machine (i7-13650HX, 20 threads,
  24 MiB L3, 23 GiB RAM, about 6 GiB free during the runs).
- Circuit families as in `mps_bench`: GHZ, brickwork (`ry`/`rz` layers and `cz` in a
  brick pattern) at depths 2–20, Ising (10 Trotter steps of `rzz`, `rx`), the QAOA
  ring (p = 1) and the benchmark QFT. Times exclude sampling, which is the same for
  both backends once the state exists.
- Load average: 1.0–4 during the cut-over and the χ sweep up to n = 24; it rose to
  6.5 during the n = 26 sweep rows and to 12 during the last trial rows (n = 26).
  Differences under about 10 % are noise.
- "bound χ" is the structural bound the issue proposed: per cut, the product of the
  operator Schmidt ranks of the two-qubit gates crossing it, capped by
  `2^min(k, n − k)`.

## 1. Where MPS overtakes the state vector

| circuit | max χ | n = 10 | 12 | 14 | 16 | 18 | 20 | 22 |
|---|---|---|---|---|---|---|---|---|
| ghz | 2 | 0.37× | 0.11× | 0.03× | 0.03× | 0.01× | 0.003× | < 0.001× |
| qaoa-ring-p1 | 4 | 2.3× | 0.74× | 0.21× | 0.17× | 0.08× | 0.03× | 0.004× |
| ising-10 | 9 | 4.4× | 1.5× | 0.43× | 0.22× | 0.16× | 0.04× | 0.01× |
| brickwork-d8 | 16 | 8.5× | 4.2× | 1.5× | 1.06× | 0.62× | 0.18× | 0.03× |
| qft | 32–127 | 220× | 280× | 260× | 370× | — | — | — |

(MPS time / state-vector time; below 1 MPS is faster.)

- The issue's premise, "the state vector is faster than MPS on every benchmark
  circuit up to n = 20", does not hold: MPS wins from n = 10–18, depending on χ.
- What does hold is that the stakes are small there. At n ≤ 20 the state vector
  took at most about 0.1 s on these circuits (Ising, n = 20: 87–101 ms), so
  choosing it costs at most about 0.1 s. A wrong MPS choice costs far more (QFT: 870 ms against 2.4 ms at
  n = 16).

## 2. Break-even bond dimension

Brickwork at depths 2–20 sweeps χ from 2 to 2^(n/2). MPS / state-vector time:

| max χ | n = 16 | 20 | 22 | 24 | 26 |
|---|---|---|---|---|---|
| 8 | 0.21× | 0.06× | 0.008× | 0.002× | < 0.001× |
| 16 | 1.1× | 0.20× | 0.03× | 0.007× | 0.002× |
| 32 | 4.2× | 0.93× | 0.16× | 0.035× | 0.008× |
| 64 | 14× | 2.8× | 0.65× | 0.17× | 0.03× |
| ≈ 120 | 41× (107) | 11× | 2.3× (112) | 0.75× (128) | 0.11× |
| ≈ 200 | 117× (168) | 40× (173) | 6.7× (164) | 3.0× (237) | 0.42× (204) |
| ≈ 330 | — | 88× (250) | 21× (271) | 11× (357) | 1.4× (329) |

(Measured max χ in parentheses where it differs from the row.)

- Break-even χ roughly doubles per two qubits: about 16 at n = 16, 32 at 20, 64–90
  at 22, 128–140 at 24, 250–300 at 26. State-vector cost grows as 2^n and MPS cost
  as χ³, so a fixed χ_auto is right for one n only. 64 is right for n = 22.
- `χ_auto(n) = 2^(⌊n/2⌋ − 5)` follows the measured break-even: 32 at n = 20, 64 at
  22, 128 at 24, 256 at 26, 512 at 28, 1024 at 30.

## 3. The structural bound does not separate the cases

| circuit (n = 22) | bound χ | max χ | MPS / SV |
|---|---|---|---|
| ising-10 | 2^11 | 9 | 0.013× |
| brickwork-d8 | 2^4 | 16 | 0.032× |
| qft | 2^11 | > 128 (a run capped at 128 stops) | 1.4× before it stops |

- The bound is tight for brickwork, but Ising and QFT get the same bound
  (`2^min(k, n − k)`): ten Trotter steps put twenty `cx` across every cut. Ising
  stays at χ = 9 only because its singular values decay. No count of gates can see
  that; the χ comes from the angles.
- So a bound-only rule would send Ising at n = 24 (MPS 4 ms, state vector 1.4 s) to
  the state vector, against the issue's own test expectation. Merging gates on the
  same pair (as fusion does) halves Ising's exponent, which is still 2^10.

## 4. A capped MPS run instead of the bound

Run MPS with `max_bond = χ_auto(n)` and `fail_on_truncation`. If the cap never
binds, the run *is* the result. A cap that does not bind changes nothing (the cut
keeps the same singular values), so the counts equal those of an explicit
`method="mps"` run with the same seed. If it binds, the run stops with
`TruncationRequired` and the state vector runs from the same seed.

Time of the capped run against the full state-vector run, at `χ_auto(n)`
(half and twice that in the bench output):

| circuit | n = 18 (16) | 20 (32) | 22 (64) | 24 (128) | 26 (256) |
|---|---|---|---|---|---|
| ising-10 | 0.14×, ran | 0.03×, ran | 0.013×, ran | 0.003×, ran | 0.001×, ran |
| brickwork-d12 | 0.54×, stop | 1.0×, stop | 0.65×, ran | 0.16×, ran | 0.03×, ran |
| brickwork-d16 | 0.41×, stop | 0.82×, stop | 0.65×, stop | 0.93×, stop | 0.42×, ran |
| qft | 5.7×, stop | 5.3×, stop | 1.4×, stop | 0.83×, stop | — |

- At `χ_auto(n)`, every capped run that finished beat the state vector.
- A stopped run wastes its time on top of the state vector. At n ≥ 22 that was at
  most 1.4× the state-vector time (QFT, 223 ms on 164 ms), and less than 1× at
  n = 24. At n = 18–20 a stopped QFT trial costs 5–6× the state vector (83–120 ms
  against 14–22 ms), which is why the trial starts above n = 20.
- Twice the cap would let QFT at n = 24 run to the end at χ = 198: 30 s against
  0.8 s. Half the cap stops brickwork-d12 that MPS would have won. The rule above is
  the middle of the three.

## Design

`method="auto"` decides as follows; nothing changes for the explicit methods or the
defaults.

1. **Stabilizer** when every op passes the stabilizer compiler and the noise model
   has no Kraus channel (Pauli gate errors and readout errors are fine), up to the
   stabilizer's qubit limit.
2. **State vector** when n ≤ 20: MPS can be faster there, but the state vector takes
   at most about 0.1 s on these circuits and never loses badly.
3. **Capped MPS, then state vector**, for 21 ≤ n ≤ 24 (the default state-vector
   limit, 256 MiB; its hard limit of 30 qubits needs 16 GiB):
   MPS with `max_bond = 2^(⌊n/2⌋ − 5)` and `fail_on_truncation`; on
   `TruncationRequired`, the state vector from the same seed.
4. **MPS** with default options for n > 24, where the default state vector cannot
   run; its truncation report is returned as for `run_mps`.

- **Reporting.** Rust `qcore_rt::run_auto` returns the counts, the backend that
  produced them and, for MPS, the truncation report. Python `run(...,
  method="auto")` returns counts as today, and `qcore.run_auto(...)` returns
  `(counts, method)`. The counts always equal an explicit run with the reported
  method and the same seed, so a result is reproduced by naming that method.
- **Seeds.** The same seed gives the same counts for a given Q-Core version. A later
  change of the thresholds can change the chosen backend and so the counts; the
  reported method keeps the result reproducible.
- **Kraus noise** rules out the stabilizer only. Both other backends run Kraus
  channels as trajectories and rerun the circuit per shot, so their ratio is the one
  measured above. Gate noise and mid-circuit measurement make MPS run per shot; a
  cap can then bind after some shots have run, and that work is wasted. The
  decision does not look at noise further.
- **`Session(method="auto")`** is not offered: a session sees its gates one at a
  time, so it cannot know the circuit's χ or whether it stays Clifford. It keeps
  rejecting unknown methods.
- **`max_bond` and `truncation_threshold`** are rejected with `method="auto"`, which
  sets them itself. `estimate(method="auto")` is out of scope.
- **The structural bound** of the issue is dropped from the decision (section 3);
  the capped run replaces it.
- **Where it lives.** The rule goes in `qcore_sim` (a new `auto` module, which can use
  the stabilizer compiler and `NoiseModel::has_kraus` without making them public),
  and `qcore_rt::run_auto` calls it. Neither `qcore_sim::noise` nor the `Backend`
  trait changes.

## Tests

`crates/qcore-sim/src/auto.rs` (the rule) and `crates/qcore-rt/tests/run_auto.rs`:
Clifford circuits (5 and 300 qubits, and with Pauli noise) run on the stabilizer; with
amplitude damping they never do; a non-Clifford GHZ at 20 qubits runs on the state
vector; GHZ with a tilted first rotation, Ising (10 steps) and the QAOA ring at 24
qubits run on MPS; the benchmark QFT at 21 qubits falls back to the state vector; at
200 qubits MPS runs uncapped. In each case the counts equal an explicit run on the
reported backend with the same seed, and for MPS the truncation report too. The
Python tests check `run_auto`, `run(method="auto")` and that `Session`, `estimate` and
`max_bond` reject `"auto"`.

Mutation checks:

| mutation | failing tests |
|---|---|
| Kraus noise no longer rules out the stabilizer | 2 |
| the capped MPS run truncates instead of stopping | 1 (`qft_falls_back_to_the_state_vector`) |

## Re-measurement after #71 (#83)

#79 (issue #71) made the MPS SVD 1.2–2.7× faster for χ ≥ 9 and GHZ about 10 %
slower. The three sweeps above were re-run with the same families, sizes and
method (`auto_bench cutover`, `chi`, `probe`; same machine). `probe` and `chi` were
run twice; the two runs agree within about 5 % except for a few state-vector cells at
n = 20 (0.08× against 0.14× at χ = 16). Load average read 1.3 during the cut-over
sweep and 11–16 during the others, from other sessions building in parallel. The
state vector uses all cores and the MPS is sequential, so load inflates the state
vector's time more; the second run, taken at the same load, and the unchanged
ratios at small n (GHZ, n ≤ 14) say the shift below is larger than that bias.
Ratios are MPS time / state-vector time as before.

**Result: the rule is unchanged.** MPS is faster everywhere it was, by 1.5–3× for
χ ≥ 32, and the break-even χ moved up by about 1.4–1.8×, so `χ_auto(n)` now sits at
about 0.55–0.7 of the break-even instead of 0.5–1.0. Every capped run that finishes
still beats the state vector, and a stopped run costs less than before.

### Cut-over (section 1)

| circuit | n = 10 | 12 | 14 | 16 | 18 | 20 | 22 |
|---|---|---|---|---|---|---|---|
| ghz | 0.45× | 0.12× | 0.03× | 0.03× | 0.005× | 0.003× | < 0.001× |
| qaoa-ring-p1 | 2.4× | 0.88× | 0.24× | 0.18× | 0.06× | 0.03× | 0.004× |
| ising-10 | 4.3× | 1.5× | 0.42× | 0.38× | 0.10× | 0.03× | 0.01× |
| brickwork-d8 | 6.9× | 3.3× | 1.07× | 0.93× | 0.29× | 0.10× | 0.02× |
| qft | 206× | 183× | 153× | 206× | — | — | — |

The ratios move by under 2× in either direction (brickwork-d8 gains most:
n = 18 0.62× to 0.29×). The n ≤ 20 state-vector rule stays: the state vector still
takes at most 0.14 s on these circuits (Ising, n = 20: 137 ms), and QFT at
n = 16 still costs 424 ms in MPS against 2 ms.

### Break-even χ (section 2)

Brickwork, depths 2–20 (measured max χ in parentheses where it differs from the row):

| max χ | n = 16 | 20 | 22 | 24 | 26 |
|---|---|---|---|---|---|
| 8 | 0.30× | 0.03× | 0.007× | 0.002× | < 0.001× |
| 16 | 0.84× | 0.08–0.14× | 0.02× | 0.006× | 0.001× |
| 32 | 2.1× | 0.54–0.65× | 0.10× | 0.02× | 0.005× |
| 64 | 7.5× | 1.4–1.9× | 0.35× | 0.09× | 0.016× |
| ≈ 120 | 20× (107) | 6.0–6.5× | 1.03–1.12× (112) | 0.33× (128) | 0.06× (119) |
| ≈ 200 | 39× (168) | 13–15× (173) | 2.7–2.8× (164) | 1.0× (237) | 0.16× (204) |
| ≈ 330 | — | 30–32× (250) | 6.4–6.7× (271) | 3.1–3.2× (357) | 0.46–0.48× (329) |

Break-even χ is now about 18 at n = 16, 45 at 20, 110 at 22, 240 at 24 and 410 at 26
(before: 16, 32, 64–90, 128–140, 250–300). The cap `2^(⌊n/2⌋ − 5)` (32, 64, 128, 256 at
n = 20, 22, 24, 26) stays below it at every size.

### Capped run at `χ_auto(n)` (section 4)

| circuit | n = 18 (16) | 20 (32) | 22 (64) | 24 (128) | 26 (256) |
|---|---|---|---|---|---|
| ising-10 | 0.09×, ran | 0.03×, ran | 0.011×, ran | 0.003×, ran | 0.001×, ran |
| brickwork-d12 | 0.38×, stop | 0.38–0.64×, stop | 0.36×, ran | 0.085×, ran | 0.016×, ran |
| brickwork-d16 | 0.33×, stop | 0.46–0.50×, stop | 0.36×, stop | 0.39×, stop | 0.16×, ran |
| qft | 7.4×, stop | 4.9–5.4×, stop | 0.98–1.03×, stop | 0.47×, stop | — |

(before: brickwork-d12 at n = 20 1.0× stop; brickwork-d16 0.82×, 0.65×, 0.93× at
n = 20, 22, 24; QFT 1.4× at n = 22 and 0.83× at n = 24.)

- Every capped run that finished beat the state vector, as before.
- A stopped run now costs at most 1.03× the state-vector time at n ≥ 22 (was 1.4×)
  and 0.5× at n = 24. At n = 18–20 a stopped QFT trial still costs 5–7× the state
  vector (61–122 ms against 8–18 ms), so the trial still starts above n = 20.
- A higher cap would not pay: brickwork-d16 at n = 24 with cap 256 runs to the end
  at 1.0× (no gain) and QFT then runs on to χ = 198 in 8.6 s against 0.75 s
  (11×). A lower cap would stop brickwork-d12 at n = 20–22 that MPS now wins.

## Late binds under noise and mid-circuit measurement (#127)

Under gate noise or mid-circuit measurement MPS runs the circuit once per shot, so
the capped trial of section 4 can bind at any shot. Until #127 a bind at shot k
discarded the k MPS shots and reran every shot on the state vector from the seed.

### Method

- `auto_bench shots 200` runs per-shot capped MPS trajectories and reports the first
  shot that needs more than the cap. `auto_bench waste 64 21,22,23,24 3` times the old
  rule (one capped run, the state vector on a bind) against
  `qcore_sim::auto::run_capped_mps` (the new rule) on the same circuit and seed (0),
  64 shots each.
- Circuits: Ising (rzz 0.2 / rx 0.2 steps, as in section 1) at the deepest step
  count whose noiseless χ fits the cap and the next one; the same Ising with every
  fourth qubit measured halfway ("mid-measure", no gate noise); and "switched", where
  qubit 0 is measured in superposition and controls (via `mcp`) a `cz` brickwork with
  `ry` layers on the other qubits, so a shot is a product state on outcome 0 and
  reaches twice the cap on outcome 1. Gate noise: depolarizing, 1e-3 after every
  one-qubit gate and 1e-2 after every two-qubit gate.
- Timing is interleaved: each repetition runs the old rule, then the new rule, then
  one state-vector sample that both sides add when they fall back, three
  repetitions per row; the table gives the median with [min–max]. The noisy state
  vector reruns the circuit per shot, so its 64 shots are scaled from 4 timed shots;
  under mid-circuit measurement it runs all 64 in its outcome tree.
- Same machine as above (i7-13650HX, 20 threads). The machine was not idle: a local
  model server used about 6 cores in bursts, and the one-minute load average read
  7.4–24 during the runs (9–13 for most rows). The state vector uses all cores and
  MPS one, so load inflates mostly the state-vector side. Rows that run the same code on
  both sides (no bind, or a bind without gate noise) measure that noise: their ratio
  spread 0.72–1.26×, so ratios within about ±30 % are noise.

### How often a cap binds late

`auto_bench shots 200`, seed 0, at n = 21 (cap 32) and n = 22 (cap 64); single runs:

| circuit | n | noiseless χ | binds at shot | worst χ of the shots before |
|---|---|---|---|---|
| ising-20 + depolarizing | 21 | 24 | never | 28 |
| ising-22 + depolarizing | 21 | 31 | 10 | 32 |
| ising-22 + amplitude damping 0.01 | 21 | 31 | 0 | — |
| ising-22 + mid-measure | 21 | 31 | never | 28 |
| ising-24 + depolarizing | 21 | 39 | 0 | — |
| ising-24 + mid-measure | 21 | 39 | 13 | 32 |
| ising-26 + depolarizing | 22 | 44 | never | 50 |

- Most runs bind at the first shot (noiseless χ above the cap) or never (χ well
  below it); then nothing or at most one trajectory is lost. Late binds come from
  circuits whose noiseless χ is within about 20 % of the cap: gate errors raise a
  trajectory's χ by up to about 1.2×, and mid-circuit measurement lowers it.
- A noiseless χ probe before the shots, as the issue proposed, would not catch them:
  ising-22 binds late with a noiseless χ of 31, under the cap of 32.

### Before and after

Times in seconds, median of three interleaved repetitions; the ratio is the median of
the per-repetition ratios, with [min–max].

| circuit | n | cap | noiseless χ | old: binds at shot | old: MPS lost | old total | new: method (max χ) | new total | new / old |
|---|---|---|---|---|---|---|---|---|---|
| ising-22 + depolarizing | 21 | 32 | 31 | 10 | 2.0 | 57.6 | mps (37) | 9.1 | 0.16 [0.16–0.17] |
| ising-23 + depolarizing | 21 | 32 | 37 | 1 | 0.3 | 55.5 | mps (40) | 17.5 | 0.31 [0.21–0.47] |
| switched-11 + depolarizing | 21 | 32 | 65 | 3 | 0.6 | 24.5 | statevector | 25.1 | 1.02 [1.01–1.03] |
| ising-22 + mid-measure | 21 | 32 | 31 | — | 0 | 3.8 | mps (28) | 3.5 | 0.99 [0.82–1.07] |
| switched-11 + mid-measure | 21 | 32 | 65 | 1 | 0.4 | 8.8 | statevector | 8.8 | 1.00 [0.99–1.00] |
| ising-29 + depolarizing | 22 | 64 | 60 | 14 | 11.9 | 131.1 | mps (73) | 46.1 | 0.36 [0.34–0.46] |
| ising-30 + depolarizing | 22 | 64 | 69 | 1 | 1.7 | 117.2 | mps (79) | 59.2 | 0.50 [0.42–0.65] |
| switched-13 + depolarizing | 22 | 64 | 129 | 1 | 2.0 | 49.2 | statevector | 51.1 | 1.04 [1.04–1.04] |
| ising-29 + mid-measure | 22 | 64 | 60 | — | 0 | 26.2 | mps (50) | 20.2 | 1.12 [0.72–1.26] |
| switched-13 + mid-measure | 22 | 64 | 129 | 2 | 2.3 | 33.3 | statevector | 33.2 | 1.00 [1.00–1.00] |
| ising-29 + depolarizing | 23 | 64 | 60 | 6 | 5.8 | 237.8 | mps (72) | 45.9 | 0.20 [0.18–0.24] |
| ising-30 + depolarizing | 23 | 64 | 69 | 5 | 4.9 | 197.7 | mps (79) | 62.7 | 0.30 [0.30–0.35] |
| switched-13 + depolarizing | 23 | 64 | 129 | 3 | 2.6 | 124.5 | statevector | 127.6 | 1.03 [1.02–1.03] |
| ising-29 + mid-measure | 23 | 64 | 60 | — | 0 | 19.5 | mps (50) | 19.3 | 1.00 [0.99–1.01] |
| switched-13 + mid-measure | 23 | 64 | 129 | 3 | 2.0 | 49.4 | statevector | 49.3 | 1.00 [0.99–1.01] |
| ising-36 + depolarizing | 24 | 128 | 114 | 28 | 102.7 | 508.3 | mps (133) | 210.0 | 0.38 [0.37–0.45] |
| ising-37 + depolarizing | 24 | 128 | 130 | 11 | 44.1 | 599.0 | mps (153) | 272.8 | 0.46 [0.46–0.50] |
| switched-15 + depolarizing | 24 | 128 | 231 | 4 | 18.4 | 267.2 | statevector | 282.9 | 1.05 [1.05–1.06] |

("old: binds at shot": the shot at which the old rule's capped run bound, "—" if
never; "MPS lost": the old run's MPS time before it fell back; "new": the method and
largest χ of the new run.) The switched + depolarizing rows come from a second run
after the final rule (below) was fixed; the Ising + depolarizing rows were timed with
an intermediate rule that raised to twice the cap, which runs the same shots on them
(their χ stays under 1.25 × the cap), and a single repetition with the final rule
gave the same method and χ on every one. The n = 24 mid-measure rows were not run.

- Before, a late bind under gate noise threw away up to 103 s of MPS shots (ising-36
  at n = 24, 20 % of the run) and then ran the state vector. Now those runs stay on
  MPS and take 0.16–0.50× the old time at n = 21–24. Late binds peak at 1.04–1.25 ×
  the cap.
- Where shots need twice the cap (switched + depolarizing), the new rule falls back
  as the old one did, one partial shot later: 1.02–1.05×, at the edge of the noise.
- Without gate noise the rule is unchanged (ratios 0.99–1.12×, noise). The MPS time
  lost there before the fallback was 4–7 % of the run.

### Variants measured and dropped

Single or interleaved runs at load 9–24, same circuits and seed:

| variant | where it lost | new / old |
|---|---|---|
| raise to twice the cap, no limit | switched-13 + depolarizing, n = 22 | 2.08 (one run) |
| raise to twice the cap, fall back when more than a quarter of the shots exceed the cap | ising-22 + depolarizing, n = 21 (shots at χ 33–37 stop it) | 1.05 [1.05–1.06] |
| raise to twice the cap, fall back when the shots cost on average more than 3 at the cap | switched-15 + depolarizing, n = 24 | 1.86 [1.82–1.87] |
| raise also without gate noise | switched-11 + mid-measure, n = 21 | 2.80 (one run) |

A shot at twice the cap costs far more than its `(χ / cap)³ = 8` shots at the cap
suggests (the whole middle of the chain sits at that χ), so even a few of them cost
more than the state vector at n = 24. Without gate noise the state vector runs the
mid-circuit circuits in its outcome tree (switched: the two outcomes once each),
which per-shot MPS cannot match.

### Rule

Under gate noise, a cap that first binds after the first shot reruns that shot from
its own generator state at 1.5 × the cap (`qcore_sim::auto::raised_cap`), and so do
the remaining shots. The run still falls back to the state vector on a bind at the
first shot or at the raised cap, or when its shots cost on average more than two
shots at the cap, a shot of bond dimension χ counting `(χ / cap)³`
(`RAISED_MEAN_COST`; a shot near the cap measured 0.16–0.52 of a noisy state-vector
shot). Shots under a cap that does not bind keep the same singular values, so the
counts and the truncation report equal an explicit uncapped `method="mps"` run with
the same seed, and that is the reported method. Without gate noise any bind falls
back, as before.

### Keeping the shots without gate noise (#137, measured, not adopted)

Without gate noise a bind at shot k still discards the k MPS shots. The MPS time
before the bind is spent whatever happens next, so keeping those shots can only save
the state vector's time for them: run the other shots on the state vector from the
generator state at the bind. Both backends draw once per measurement and the shots
before a bind are untruncated, so the kept shots are the state vector's own first k
shots unless a draw falls within rounding of an outcome threshold (equal in all four
late binds below).

`auto_bench keep 64 N 5` times, on the same circuits as above (seed 0, 64 shots), the
state vector for all shots from the seed (the rule), for the other shots from the
generator state at the bind (the variant), and the rule again as a same-code control,
in five interleaved repetitions whose first side alternates; the capped MPS time is
the same on both sides and left out. Median [min–max]; each run held the shared
benchmark lock (no other benchmark ran), load is the one-minute average before and
after the row.

| circuit | n | cap | binds at shot | rule (s) | variant (s) | variant / rule | control / rule | kept = state vector | load |
|---|---|---|---|---|---|---|---|---|---|
| ising-24 + mid-measure | 21 | 32 | 13 | 25.3 | 19.5 | 0.80 [0.68–1.80] | 0.92 [0.82–2.59] | yes | 10.5–9.3 |
| switched-11 + mid-measure | 21 | 32 | 1 | 4.33 | 4.23 | 0.98 [0.96–1.02] | 1.00 [0.99–1.01] | yes | 9.6–7.6 |
| switched-13 + mid-measure | 22 | 64 | 2 | 19.3 | 18.9 | 0.98 [0.96–1.05] | 1.03 [0.97–1.10] | yes | 8.0–6.5 |
| switched-13 + mid-measure | 23 | 64 | 3 | 77.0 | 80.9 | 1.00 [0.91–1.14] | 0.99 [0.74–1.13] | yes | 12.3–11.3 |

The other Ising mid-measure depths at n = 21–23 never bind or bind at the first shot.
The variant saves about k / N of the state-vector time where it pays per shot (a
terminal `measure_all` after a mid-circuit measurement adds one tree node per
measurement and shot: 51 / 64 = 0.80 for ising-24) and nothing where the outcome tree
shares the work (switched: 0.98–1.00, noise). Since its counts would equal an explicit
state-vector run only up to rounding at a draw, the gain did not justify weakening that
guarantee: the rule is unchanged and any bind without gate noise still falls back.
