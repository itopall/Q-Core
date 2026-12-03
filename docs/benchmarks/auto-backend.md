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
