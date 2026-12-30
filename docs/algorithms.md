# Reference algorithm library (M17): design record

**Status:** approved by the owner (#243) with the proposed answer to each open point
(recorded at the end). Proposal #241 (PR #242). All slices are in: the QPE start-state
hook (#245), Simon (#247), amplitude estimation (#248), order finding and Shor (#249),
Python, the guide and the examples (#253) and the close-out (#255). Builds on
M1 (`qcore-algo`), M13 (`docs/variational.md`: `controlled`, `phase_estimation`,
`phase_estimation_powers`) and M14 (nothing here needs the optimizers).

**Goal.** `qcore-algo` gains Simon's algorithm, amplitude estimation (a QPE-based form
and one without phase estimation) and order finding with Shor's factoring for small N,
each with analytic references, the classical post-processing, and a Python surface
(M17 row in `docs/DESIGN.md`, #241). No change to the IR, to any backend, to `run` or
to the OpenQASM 3 subset.

**Reference.** Simon and amplitude estimation get Aer fixtures for the same gate list
(the M13 precedent: the reference is Aer running the circuit Q-Core runs, so a
convention slip in the builder cannot hide). Shor gets one small Aer fixture and
analytic references for the rest. Every algorithm also gets a closed-form output
distribution.

## What happens today

- `qcore-algo` builds circuits as plain functions returning `Circuit` (no
  measurements for the oracle algorithms, `n` clbits where the caller measures), and
  takes qubit counts through `check_register` (1 to 63, `AlgoError::InvalidRegisterSize`).
- `phase_estimation_powers(m, powers)` applies H on the `m` evaluation qubits, one
  controlled `powers[j]` per qubit, and the reversed inverse QFT. It starts the target
  register in `|0…0⟩`; a caller who needs another start state must prepend ops, which
  the function gives no way to do (its doc says to "prepare it before these ops").
- `append_controlled` makes every unitary op controlled with no global-phase error,
  but the IR has no global phase, so a circuit's unitary is exactly its gate product.
- There is no multi-controlled X; the library builds it as `h`, `Mcp(π)`, `h`
  (`controlled.rs`, `Cx` case).

## D1. Simon's algorithm

```rust
/// Simon circuit for the hidden string `secret` (non-zero): inputs 0..n, outputs n..2n,
/// n clbits for the input register.
pub fn simon(n: usize, secret: u64) -> Result<Circuit, AlgoError>;
/// The non-zero string orthogonal (mod 2) to every sample, if the samples determine it.
pub fn simon_recover(n: usize, samples: &[u64]) -> Result<Option<u64>, AlgoError>;
```

- **Oracle.** `f(x) = x ⊕ x_j·s` with `j` the lowest set bit of `s`: copy `x` into the
  output register with `n` `Cx` gates, then `Cx(j, n+i)` for every set bit `i` of `s`
  (for `i = j` this cancels the copy, so output bit `j` is constant 0). `f(x) = f(x ⊕ s)`
  because `s_j = 1`, and `f` is two-to-one for every `s ≠ 0`. The oracle is exact and
  uses no ancilla.
- **Circuit.** `H` on the inputs, the oracle, `H` on the inputs. No measurement is
  included (as DJ and BV); the caller measures the input register.
- **Distribution.** The input register is uniform on `{y : y·s = 0 mod 2}`, `2^(n−1)`
  values of probability `2^(1−n)` each (analytic reference, 1e-12).
- **Recovery.** `simon_recover` is classical Gaussian elimination over GF(2): it
  accepts the samples as the rows of a system, needs `n − 1` independent rows, and
  returns the single non-zero `s` orthogonal to all of them, or `None` when the rank is
  below `n − 1`. It lives in the library (pure, deterministic, no RNG), so Rust and
  Python callers and the tests share it.
- **Errors.** `AlgoError::ZeroSecret` (a one-to-one function is not Simon's promise);
  `MaskOutOfRange` for a secret or sample outside `n` bits. Width is `2n`, so the
  state-vector limit applies as usual.
- **Aer fixture.** `m17_simon.json`: the state-vector probabilities of the input
  register for several `(n, s)` (n up to 5), against Aer within 1e-10.

## D2. Amplitude estimation

Let `A` be a state-preparation circuit on `n` qubits and `χ` a phase oracle that flips
the sign of the good basis states, so `a = ‖P_good A|0⟩‖² = sin²θ`.

```rust
/// Q = A (2|0⟩⟨0| − I) A† · χ as a circuit on the state qubits, exact including sign.
pub fn grover_operator(state_prep: &Circuit, oracle: &Circuit) -> Result<Circuit, AlgoError>;
/// A, then Q^k (the circuit that maximum-likelihood estimation runs), n clbits.
pub fn grover_power(state_prep: &Circuit, oracle: &Circuit, k: usize) -> Result<Circuit, AlgoError>;
/// A, then phase estimation of Q on m evaluation qubits (evaluation qubits first), m clbits.
pub fn amplitude_estimation(m: usize, state_prep: &Circuit, oracle: &Circuit) -> Result<Circuit, AlgoError>;
/// `sin²(π k / 2^m)`, with k read as `phase_from_bits` reads it.
pub fn amplitude_from_bits(bits: u64, m: usize) -> Result<f64, AlgoError>;
/// Phase oracle for a list of basis states (the construction `grover` uses).
pub fn good_state_oracle(n: usize, good: &[u64]) -> Result<Circuit, AlgoError>;
/// Maximum-likelihood estimate from `(k, shots, good_hits)` per Grover power.
pub fn mlae(data: &[PowerCount]) -> Result<AmplitudeEstimate, AlgoError>;
```

- **The sign of Q.** `2|0⟩⟨0| − I = −(I − 2|0⟩⟨0|)`, and `X…X · MCZ · X…X` gives
  `I − 2|0⟩⟨0|` without the minus. The eigenphases of `Q` are `±2θ` only with the
  minus sign; without it they are `π ± 2θ`. The IR has no global phase, so the library
  writes `−I` as the gate sequence `Z X Z X` on one state qubit (`ZXZX = −I`), and
  `append_controlled` then controls it exactly (as a `Z` on the control). Decision
  below; the analytic test fixes the sign (D5).
- **QPE form.** `A` on the state qubits, then the QPE of D5 of `docs/variational.md`
  with `U = Q` through `phase_estimation_powers`, where `powers[j]` is `Q` repeated
  `2^j` times. `A` must come before the controlled ops, so this needs the
  start-state hook of D4 below. The estimate is `a ≈ sin²(π k / 2^m)`; `k` and
  `2^m − k` give the same value, as the two eigenphases `±2θ` demand.
- **Without phase estimation.** `grover_power(k)` for `k` in a schedule the caller
  chooses (the usual one is `0, 1, 2, 4, …`), `N_k` shots each, `h_k` good outcomes
  counted by the caller (a state is good when the oracle flips it, which the caller
  knows). `mlae` maximises `Π sin²((2k+1)θ)^{h_k} cos²((2k+1)θ)^{N_k−h_k}` over
  `θ ∈ [0, π/2]`: a fixed grid of `4·Σ(2k+1)` points, then golden-section refinement
  of the best cell. No RNG, so the result is a pure function of the data. The result
  carries `theta`, `amplitude = sin²θ` and `std_error`, the Cramér–Rao bound
  `|sin 2θ| / (2·sqrt(Σ N_k (2k+1)²))`. At `a ∈ {0, 1}` the bound is 0 and the estimate
  exact (no shot can disagree); tests use interior values.
- **Why the runner is not here.** `qcore-algo` depends on `qcore-ir` and `qcore-sim`
  only, so it builds circuits and reads counts; the shot loop belongs to `qcore-rt`
  callers, the Python module and the example.
- **Errors.** `RegisterMismatch` when `oracle` and `state_prep` widths differ,
  `NotControllable` (measurement, reset, control flow in `A` or the oracle),
  `InvalidRegisterSize`; `EmptyData` and `ZeroShots` for `mlae`.
- **Aer fixture.** `m17_amplitude.json`: `grover_power` state probabilities for a small
  `A` and oracle at `k = 0…3` (1e-10), and the evaluation-register distribution of
  `amplitude_estimation` for `m = 3, 4` (5σ on counts, 1e-10 on probabilities).

## D3. Order finding and Shor

```rust
/// Circuit for the permutation |y⟩ → |c·y mod N⟩ (identity for y ≥ N) on ⌈log₂N⌉ qubits.
pub fn modular_multiplier(c: u64, n: u64) -> Result<Circuit, AlgoError>;
/// Order finding for `a` mod `n`: m evaluation qubits, then ⌈log₂ n⌉ target qubits
/// starting in |1⟩; m clbits for the evaluation register.
pub fn order_finding(a: u64, n: u64, m: usize) -> Result<Circuit, AlgoError>;
/// The order `r` (a^r ≡ 1 mod n) suggested by one measurement, if any.
pub fn order_from_bits(bits: u64, m: usize, a: u64, n: u64) -> Result<Option<u64>, AlgoError>;
/// Non-trivial factors from an order, if the standard conditions hold.
pub fn factors_from_order(a: u64, r: u64, n: u64) -> Result<Option<(u64, u64)>, AlgoError>;
/// 2⌈log₂ n⌉, the evaluation size that guarantees the continued-fraction step.
pub fn default_evaluation_qubits(n: u64) -> usize;
```

- **Layout.** Evaluation qubits `0..m`, target register `m..m+t` with `t = ⌈log₂ n⌉`,
  as `phase_estimation_powers`. With `m = 2t` the widths are 12 qubits for `n = 15`,
  15 for 21 and 18 for 35 (all inside the state-vector default).
- **Controlled multiplication.** `powers[j]` is `modular_multiplier(a^(2^j) mod n, n)`,
  with the power computed classically, so the circuit has `m` controlled blocks, not
  `2^m − 1` repeats. `a` must be coprime to `n` with `1 < a < n`
  (`AlgoError::NotCoprime`, `InvalidBase`), `n ≥ 3` (`InvalidModulus`).
- **The multiplier.** A permutation of `2^t` basis states, identity above `n`, built
  as a product of transpositions of basis states: for each cycle, adjacent transpositions
  `(c₀ c₁)(c₁ c₂)…`, and a transposition `(u v)` is a Gray-code path of multi-controlled
  X gates from `u` to `v` (`2d − 1` of them for Hamming distance `d`, X-conjugated for
  the zero controls), each built as `h`, `Mcp(π)`, `h`. Every gate is an existing IR
  op, so `append_controlled` controls it exactly and every backend and determinism
  rule applies unchanged. Cost: at most `n − 1` transpositions of at most `2t − 1`
  multi-controlled gates each, so about 400 for `n = 35`; the controlled blocks are
  about `m` times that, a few thousand `Mcp` ops, small against the `2^18` state.
- **Post-processing.** `φ = k / 2^m` as `phase_from_bits`; continued-fraction
  convergents `p/q` of `φ` with `q < n`; the candidate order is the smallest `q'` among
  the denominators and their small multiples (up to a stated bound) with
  `a^{q'} ≡ 1 mod n`. `factors_from_order` needs `r` even and `a^{r/2} ≢ −1 mod n`, then
  returns `gcd(a^{r/2} ± 1, n)` when both are non-trivial. All integer arithmetic in
  `u128`, `n < 2^32`.
- **Retry loop.** One attempt is one circuit run and one `order_from_bits`; choosing
  `a`, repeating on failure and reading the gcd shortcut (`gcd(a, n) > 1`) are the
  caller's, shown in the example, not a library function that would need a runner.
- **Analytic reference.** With the target in `|1⟩ = (1/√r) Σ_s |u_s⟩`, the
  evaluation register is the mixture over `s` of the QPE distribution for the phase
  `s/r`: `P(k) = (1/r) Σ_s |(1/2^m) Σ_j e^{2πi j (s/r − k/2^m)}|²`. The state-vector
  probabilities match it within 1e-12, and the single-attempt success probability
  (the mass of the `k` for which `order_from_bits` and `factors_from_order` succeed)
  follows from it exactly; measured success rates stay within 5σ of it.
- **Aer fixture.** `m17_shor.json`: `order_finding(7, 15, 8)`'s evaluation-register
  probabilities against Aer within 1e-10 (the circuit is in the fixture as QASM text;
  `mcphase` with constant angles parses since #91).

## D4. The start-state hook in `phase_estimation`

Amplitude estimation (state preparation `A`) and order finding (`|1⟩`) both need ops
before the controlled powers, and the two QPE functions fix the target at `|0…0⟩`.

```rust
/// As `phase_estimation_powers`, with `prep` applied to the target register first.
pub fn phase_estimation_powers_from(m: usize, prep: &Circuit, powers: &[Circuit]) -> Result<Circuit, AlgoError>;
```

`phase_estimation` and `phase_estimation_powers` keep their bodies, so the circuits
(and the M13 fixtures) are unchanged. This is the first slice, small and prerequisite to
D2 and D3, so that those can be built in parallel afterwards.

## D5. Acceptance and verification

- **Analytic** (1e-12 on state-vector probabilities): Simon's uniform distribution on
  `s^⊥`; for amplitude estimation, the QPE distribution of the two eigenphases `±2θ`
  with the weights of `A|0⟩` on the two eigenvectors (`a = sin²(π j/2^m)` with integer
  `j` peaks at `k = j` and `2^m − j` with total probability 1, which also fixes the
  sign of `Q`); `Q^k` success probability `sin²((2k+1)θ)`, the `grover` formula;
  Shor's mixture above.
- **Aer** (1e-10 on probabilities, 5σ on counts): the three fixtures above, built by
  `tools/gen_aer_fixtures.py` (new section per slice, new file per slice, never
  hand-edited), read by new tests in `crates/qcore-algo/tests/`.
- **Classical post-processing:** exhaustive on small inputs: every `s` for `n ≤ 4`
  with all `2^(n−1)` samples recovers `s`; `order_from_bits` returns a true order for
  every `k` it answers on `n = 15, 21, 35` and every coprime `a`, checked against the
  brute-force order; `factors_from_order` against trial division.
- **Statistical:** Shor factors 15, 21 and 35 within a stated number of attempts at a
  seed; `mlae` on counts drawn at several `a` stays within 5σ of the true amplitude on
  the test set, and beats the plain `a ≈ hits/shots` at the same total shots for
  `k` up to 8 (variance, as M10's estimator criterion).
- **Mutation:** each new test is confirmed to fail on a deliberate mutation (the sign
  of `Q`, the lowest-bit choice in the oracle, an off-by-one in the continued fraction).
- **Determinism:** every circuit is a function of its inputs; the new circuits are added
  to `qcore-sim/tests/kernel_equivalence.rs` for bitwise independence from thread count,
  fusion, blocking and remapping. `mlae` and `simon_recover` use no RNG.
- **Unchanged:** counts per seed of every existing circuit; `AlgoError` gains variants
  (`ZeroSecret`, `InvalidModulus`, `InvalidBase`, `NotCoprime`, `EmptyData`,
  `ZeroShots`), so code that matches it exhaustively needs new arms.

## D6. Python, guide, example

`qcore` gains `simon`, `simon_recover`, `good_state_oracle`, `grover_operator`,
`grover_power`, `amplitude_estimation`, `amplitude_from_bits`, `mlae`,
`modular_multiplier`, `order_finding`, `order_from_bits`, `factors_from_order`,
`default_evaluation_qubits`, with type stubs and docstrings generated from
`bindings/python/src/lib.rs` as for the rest (#106, #135). A guide page
(`docs/guide`, `tools/sync_guide.py`) covers all three with a runnable example each; the
Shor example loops over bases with a seed per attempt. One slice, one PR: the
binding's `lib.rs` is shared, so it follows the Rust slices.

## Out of scope

HHL and linear-systems solvers, chemistry Hamiltonians, noise-specific error
mitigation, new backends, any IR change (a permutation gate, a global phase),
Beauregard's QFT-adder arithmetic (a candidate follow-up that would make the gate count
polynomial; one control qubit with feed-forward came in #532, with a width of `t + 1`), iterative amplitude
estimation with confidence-interval schedules (Grinko et al.), Shor for `n ≥ 2^32` or
beyond the simulator's width, period finding for generic functions, and Simon on noisy
backends beyond what `run` already does.

## After D3: one control qubit (#532)

`iterative_order_finding(a, n, m)` is `iterative_phase_estimation_from` (M23,
`docs/variational-extensions.md`, D6) with the multipliers of D3: one control qubit,
measured and reset after each of the `m` rounds, and the target register. The width is
`⌈log₂ n⌉ + 1` instead of `m + ⌈log₂ n⌉`: 5, 7 and 9 qubits for 15, 35 and 143, where D3
needs 12, 18 and 24. The classical register has D3's distribution key for key, so
`order_from_bits` decodes it unchanged.

- **What stays the same.** The multipliers are D3's permutations, so the gate count still
  grows with `n` and the 32-bit limit on `n` holds. The width alone shrinks; Beauregard's
  adders, which would make the gate count polynomial, stay out.
- **Running it.** The circuit measures in the middle, so it runs shot by shot, or through
  `DensityMatrix::outcome_average` for exact probabilities (one branch per outcome, so slow
  for large `m`).
- **Tests.** Exact distributions for every base of 15 and two of 21, against D3's circuit
  and the analytic mixture; the Aer fixture of D3 holds for the new circuit too; 35 and 143
  factor in a few shots; the circuit is built from the same multipliers as D3's.
- **Python** does not get the function yet: its binding needs building, which was not
  done here.

## Delivery

1. This record (#243), the proposal (#241).
2. `phase_estimation_powers_from` (D4) — small, first.
3. In parallel, each with its Aer fixture and tests: Simon (D1); amplitude estimation
   (D2); order finding and Shor (D3). Different files; the shared edits are the module
   list in `lib.rs`, the error variants and the fixture generator's `main`, which
   merge trivially.
4. Python, the guide and the examples (D6).
5. The close-out, then the release.

## Owner decisions (2026-12-14)

The owner took the proposed answer to each point; the first alternative not taken is
named.

1. **Simon with `s = 0`.** An error (`ZeroSecret`): the promise is two-to-one.
   (Not taken: accepting 0 and building the identity copy, a one-to-one function whose
   output is uniform over all strings and whose recovery is meaningless.)
2. **Amplitude estimation's good set.** A phase-oracle circuit given by the caller, with
   `good_state_oracle` for a list of basis states. (Not taken: a list of good states
   only, which cannot express a predicate on a subset of qubits without listing every
   matching state.)
3. **The sign of `Q`.** Written into the circuit as `ZXZX` so the eigenphases are
   `±2θ`. (Not taken: a global phase in the IR, which every backend would have to honour,
   or estimating `π ± 2θ` and subtracting, which makes `Q` differ from the textbook
   operator and from every reference.)
4. **Modular multiplication.** Exact permutation by transpositions of basis states,
   `3t` qubits. (Not taken: adding a permutation gate to the IR; Beauregard's adder
   construction, polynomial in gates and narrow in width but far more code, kept as a
   follow-up.)
5. **Maximum-likelihood estimator.** A pure function of `(k, shots, hits)` with a
   Cramér–Rao `std_error`; the runner stays outside the crate. (Not taken: an
   estimator that owns a backend and a seed, which pulls `qcore-rt` into `qcore-algo`.)
6. **Evaluation register for Shor.** The caller passes `m`, with
   `default_evaluation_qubits = 2t`. (Not taken: fixing `m = 2t`, which blocks the
   cheaper `m = t + 2` runs that are enough for `n = 15`.)
7. **Aer for Shor.** One small fixture (`n = 15`, `a = 7`); larger `n` against the
   analytic mixture only. (Not taken: a fixture per modulus, whose QASM would run to
   thousands of lines for `n = 35`.)
8. **Retry loop.** In the example and Python, not in `qcore-algo` (D3). (Not taken: a
   `shor(n, seed)` library function, which needs a runner.)
