# Pauli propagation: design record

**Status:** implemented with #549; the merge waits for the owner. Measurements:
[`docs/benchmarks/pauli-propagation.md`](benchmarks/pauli-propagation.md).

**Goal.** Expectation values `⟨0…0|U† O U|0…0⟩` of circuits with more than 100 qubits that
are neither Clifford (stabilizer) nor weakly entangled along a line (MPS), with an honest
statement of how far the value can be off.

**Prior work.** The method and its truncations are described in
[Rudolph et al., arXiv:2505.21606](https://arxiv.org/abs/2505.21606); IBM's
[`pauli-prop`](https://qiskit.github.io/pauli-prop) and NVIDIA's
[cuPauliProp](https://docs.nvidia.com/cuda/cuquantum/latest/cupauliprop/overview.html) are
two other implementations. This one shares no code with them.

## The method

`O = Σ c_k P_k` moves backwards through the circuit, gate by gate: `P → U_g† P U_g`. A
Clifford gate turns a Pauli string into one other string. A rotation `exp(−i θ G / 2)` about
a string `G` leaves `P` alone when the two commute and otherwise gives
`cos θ · P + sin θ · iGP`, two strings. At the end, a string of I and Z has the value 1 on
|0…0⟩ and any other string 0, so the result is a sum of coefficients. The number of qubits
only sets the length of a string; the cost is the number of strings, which can double with
every non-Clifford rotation inside the observable's light cone.

## Decisions

- **Not a `Backend`.** The trait runs shots, and this method has no state to draw one from.
  It is a function beside `expectation`: `qcore_sim::pauli_prop::propagate`,
  `qcore_rt::pauli_propagation` with a sparse-term form, and Python
  `qcore.pauli_propagation`. `method="auto"`, `estimate`, `Session` and the gradients do not
  use it.
- **Terms are labels of any width**, as `Session::expectation_labels` takes them, because
  `Observable` stops at 64 qubits.
- **Clifford gates never touch the strings.** The circuit is first written as
  `U = C · R_m … R_1` with `C` Clifford: a frame holds the images `C† X_q C` and
  `C† Z_q C`, each Clifford gate updates a few of them, and a rotation about `Z_q` becomes one
  about the image of `Z_q`. An `rzz` written as `cx, rz, cx` costs one rotation, not three
  passes. An angle counts as a multiple of π/2 only within a few rounding errors: the
  stabilizer backend's wider test (1e-9) would put an error into the value that the bound does
  not know of.
- **A phase on k qubits** is `2^k − 1` commuting rotations about Z strings by `± λ / 2^{k−1}`,
  exactly; more than 16 qubits is an error (`PhaseTooWide`).
- **A rotation turns pairs in place.** `P` and `iGP` rotate into each other, so the sum is a
  hash table and a rotation looks up each partner. The hash is the XOR of one random word
  per bit, so `hash(iGP) = hash(P) ⊕ hash(G)`: the 64 shards of the table pair up, and
  threads work on different pairs without locks or `unsafe`. The shard count and the hash
  seed are fixed and every sum runs in shard order, so results are the same bits on any
  number of threads.
- **Strings that can only give 0 are removed at no error.** Once no rotation still to come has
  an X or Y on some qubit, a string with an X or Y there stays off the diagonal. This keeps
  the first layers of a circuit, the last ones on the way back, from doubling the sum: the
  127-qubit kicked Ising circuit of the benchmarks at five steps peaks at 2 774 strings
  instead of about 2.1 million.

## How far off the value can be

Two cuts keep the sum small: `min_coeff` drops a string that a rotation leaves below it, and
`max_terms` drops the smallest beyond a count.

A dropped `c · P` would have added `c · ⟨φ|P|φ⟩` to the result, `φ` being the state the rest
of the circuit prepares, and `|⟨φ|P|φ⟩| ≤ 1`. So the error is at most the sum of all dropped
`|c|`: `error_bound`. It holds for every circuit and every cut, up to floating-point rounding.
In the circuits tested without a cut, rounding stayed below 1e-12.

The bound adds up the worst case of every drop. The measured errors are 14 to 310 000 times
smaller, because dropped strings mostly have small values and opposite signs. How much smaller
cannot be known from the run, so nothing in the result claims it. When the bound
reaches `Σ |c_k|` of the observable, it says no more than the observable alone;
`bound_is_informative` is then false and the error is not known. Rerunning with a smaller cut
shows whether the value still moves, which is a hint and not a guarantee: values can agree and
be wrong together.

Defaults: `min_coeff = 1e-6`, `max_terms = 2^20`. They bound memory (about 150 MiB at 127
qubits) and time (17 s for the hardest benchmark circuit on 4 cores), not the error.

A cut by Pauli weight, which some implementations have, is left out: its guarantee is an
average over random circuits, and in the Clifford frame a string's weight is not the
physical one.

## Checks

`crates/qcore-sim/tests/pauli_propagation.rs`, `crates/qcore-qasm/tests/pauli_propagation_aer.rs`:

- random circuits of every op on five qubits equal the state vector within 1e-12 without a cut,
  and stay inside the bound with either cut;
- 300-qubit Clifford circuits equal the stabilizer tableau exactly;
- 200-qubit Ising chains equal their free-fermion solution, computed in the test from
  `2n × 2n` rotations of Majorana operators, within 1e-12;
- a 130-qubit chain with a longitudinal field agrees with the MPS backend;
- an 11 × 11 grid equals the state vector of the observable's 13-qubit light cone within 1e-12;
- phase gates on up to seven of 150 qubits equal their closed form;
- Aer's `matrix_product_state` values of `fixtures/aer/m7_mps.json` (24 to 48 qubits) lie
  within the bound, and within 1e-4;
- the same bits on 1, 2, 3 and 5 threads.

## Left out

Noise (Pauli channels only shrink coefficients here, so it would suit the method), gradients,
other start states than |0…0⟩, several observables in one pass, and the game bindings, whose
registers have at most 20 qubits.
