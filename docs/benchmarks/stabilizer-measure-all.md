# Stabilizer backend: many-shot measure-all (#72)

## Problem

`StabilizerBackend::run_shots` with terminal measurements ran the gates once, then
cloned the tableau and measured every qubit for every shot. A random measurement
does a rowsum on every row with an X bit on the measured qubit, O(n²/64) word
operations, so measuring all n qubits costs O(n³/64) per shot: tens of
milliseconds at 1000 qubits and seconds at 5000.

## Design: a measurement plan

The Aaronson–Gottesman measurement updates the Pauli bits of the tableau in a way
that does not depend on earlier outcomes; only the signs do. A rowsum sets
`r_h ← r_h ⊕ r_i ⊕ c` with `c` fixed by the Pauli bits, and a random outcome sets
one sign to a fresh bit. So, over GF(2), every sign is a constant plus the parity
of some of the random outcomes drawn so far, and every terminal measurement is
either "the next random bit" or "a constant XOR a parity of earlier random bits".

`StabilizerState::measure_plan` runs the measurement sequence once on a copy of
the prepared state with the outcomes left symbolic. Next to each stabilizer's
constant sign it keeps a bit vector over the random outcomes (its "form"). Since
only measurements follow, a stabilizer with a nonzero form is a product of the
`Z_q` rows that random outcomes created and has no X bit, so a random
measurement's pivot always has a zero form and only determined measurements
combine forms (checked by a `debug_assert`). Destabilizer signs are never read
and keep no form. The plan is a list of (clbit, outcome) with each outcome
`Random(j)` or `Fixed { constant, parity }`.

`MeasurePlan::sample` gives one shot: it draws the r random bits with
`next_f64() < 0.5`, one per random outcome in measurement order, exactly as
`StabilizerState::measure` does, then writes every clbit. A shot costs r draws
plus O(m · r / 64) word operations for m measurements, against O(m · n² / 64)
before. Building the plan costs about one old shot.

## Reproducibility

Counts per seed are **unchanged**: the plan draws the same number of values from
`SeededRng`, in the same order, with the same threshold, and maps them to the
same outcomes as measuring a copy per shot; readout errors still draw after the
shot's measurements. No decision under fixed decision 4 is needed.

Checked by `stabilizer::tests::plan_gives_the_same_bits_and_draws_as_measuring_a_copy`
(n = 1 … 130, shuffled orders, repeated qubits, overwritten clbits, shot-by-shot
bits and the generator's next value) and
`backend_shots_match_the_per_shot_path_with_readout_noise` (70 qubits, readout
error). Each of these mutations fails both tests: dropping the form XOR of a
determined measurement, dropping the constant, not setting the random bit in the
new stabilizer's form, an off-by-one parity, and flipping the draw threshold.
Exactness against the state vector: `measured_counts_match_state_vector_probabilities`
(now on the plan path) and
`shuffled_partial_and_repeated_terminal_measurements_match_the_state_vector`.
The Qiskit `StabilizerState` fixtures (`fixtures/aer/m6_stabilizer.json`) hold
Pauli expectations of non-Z labels only, so they check the tableau the plan starts
from, not the sampled bits.

Mid-circuit measurement, reset and gate errors keep the per-shot path.

## Measurements

`cargo run --release -p qcore-sim --example stabilizer_bench`: 10·n random H, S and
CX gates, then `measure_all`, single-threaded, median of 3. "Old per shot" measures
a clone of the prepared state; "new per extra shot" is
`(t(1000 shots) − t(1 shot)) / 999` through `run_shots`. i7-13650HX, 2026-12-02,
three runs while other sessions kept the machine loaded (load average 18–22 on 20
threads), so absolute times vary by up to 3× between runs.

| n | run | gates | old per shot | new: gates + plan | new per extra shot | 1000 shots old (est.) | 1000 shots new |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0.001 s | 0.181 ms | 0.001 s | 1.3 µs | 0.2 s | 0.002 s |
| 100 | 2 | 0.000 s | 0.110 ms | 0.001 s | 1.0 µs | 0.1 s | 0.002 s |
| 100 | 3 | 0.000 s | 0.105 ms | 0.001 s | 1.0 µs | 0.1 s | 0.002 s |
| 1000 | 1 | 0.053 s | 39.5 ms | 0.097 s | 26.6 µs | 39.6 s | 0.124 s |
| 1000 | 2 | 0.032 s | 29.7 ms | 0.061 s | 35.2 µs | 29.7 s | 0.097 s |
| 1000 | 3 | 0.022 s | 22.3 ms | 0.045 s | 8.6 µs | 22.4 s | 0.054 s |
| 5000 | 1 | 9.53 s | 4808 ms | 6.22 s | 679 µs | 4818 s | 6.90 s |
| 5000 | 2 | 3.54 s | 3549 ms | 6.96 s | 3075 µs | 3552 s | 10.03 s |
| 5000 | 3 | 2.68 s | 4666 ms | 7.05 s | 941 µs | 4668 s | 7.99 s |

The old 1000-shot column is `gates + 1000 × old per shot`, not run in full.

Per shot the plan is 100–140× faster at 100 qubits, 800–2600× at 1000 and
1100–7000× at 5000; 1000 shots of 5000 qubits drop from about an hour to under
10 s, most of it the gates and the one symbolic measure-all. A single shot costs
about the same as before (the plan replaces the one measure-all).

## Limits and next steps

- The plan itself is still O(n³/64), one measure-all; any approach that reduces the
  stabilizers to a Z-basis form needs a Gaussian elimination of the same order.
- Forms are dense bit vectors; for states with few random outcomes per measured
  parity a sparse form would cut the per-shot cost further.
- The per-shot path for mid-circuit measurement and reset could use the same idea
  between resets (branch sharing), as noted in `docs/DESIGN.md`.
