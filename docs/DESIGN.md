# Q-Core design

## Goal

One quantum core for every use: algorithms, physics/noise simulation and games.
The IR is the contract (the core's "ISA"); everything else is a layer or plugin.
First consumer: **algorithms**, because their results are mathematically checkable.

## Fixed decisions

1. **Language:** Rust (Cargo workspace). Python bindings via PyO3 come in M2.
2. **Qubit ordering:** little-endian, same as Qiskit (qubit 0 is the least
   significant bit of the basis-state index). Required for Aer cross-checks and
   QIT integration; changing it later is expensive.
3. **Backends declare capabilities** (max qubits, gate set, noise support) so the
   runtime can pick one. Built: StateVector (any gate, ≤ 30 qubits), Stabilizer
   (`qcore_sim::stabilizer`, M6), MPS (`qcore_sim::mps`, M7) and DensityMatrix
   (`qcore_sim::density`, M8, ≤ 14 qubits; design in
   `docs/benchmarks/density-matrix-model.md`, summarised under the M8 milestone).
   - The stabilizer backend is an Aaronson–Gottesman tableau with bit-packed rows:
     O(n) per gate, O(n²) per measurement, about n²/4 bytes. It runs Clifford ops
     only: H, S, S†, X/Y/Z, rotations by multiples of π/2, cx, cz, swap, cp/mcp with
     λ ≡ 0 or π, plus measure and reset.
   - Every op is compiled before the state is touched; anything else fails with
     `SimError::NotClifford { index }`.
   - It accepts Pauli gate errors and readout errors; Kraus channels fail with
     `SimError::UnsupportedNoise`.
   - Global phase is not tracked.
   - Terminal measurements without gate errors are sampled from a measurement plan
     (#72, `docs/benchmarks/stabilizer-measure-all.md`): the gates run once, the
     measurements run once with symbolic outcomes, and each shot draws its random
     outcomes and evaluates the rest as parities of them, O(m·r/64) for m
     measurements and r random outcomes instead of O(m·n²/64). The draws are the
     same as measuring a copy per shot, in the same order, so counts per seed are
     unchanged from earlier versions. Mid-circuit measurement and reset without gate
     errors share work through the outcome tree (decision 5); gate errors keep the
     per-shot path.
   - The MPS backend (design `docs/benchmarks/mps-backend-model.md`, measurements
     `docs/benchmarks/mps-backend.md`) keeps site tensors in mixed canonical form and
     runs any gate:
     - Truncation follows Aer's rule (relative discarded weight ≤ 1e-16 by default,
       optional bond cap). Every run reports its discarded weight and a fidelity
       lower bound (`TruncationReport`, `qcore_rt::run_mps`), and
       `fail_on_truncation` turns a binding cap into an error. The bound is
       `cos²(Σ arcsin √ε)` over the cuts: each cut turns the state by that angle and
       angles add. Until #63 it was `Π (1 − ε)`, which a test showed can exceed the
       true fidelity once there are several cuts.
     - Distant two-qubit gates swap the second qubit next to the first and back,
       except diagonal ones (`cz`, `cp`, a fused `rzz`), which are a
       bond-dimension-2 operator over their span plus one compression sweep (#63), as
       phases on 3+ qubits always were, so there is no limit on their size.
     - Gate fusion (`MpsOptions::fuse`, default on, runs without gate errors only):
       one-qubit gates fold into a pending matrix per qubit and into the next
       two-qubit gate on that qubit; later gates on the same pair multiply into the
       block, so `rzz` (cx, rz, cx) costs one SVD instead of two. Blocks on disjoint
       qubits stay open side by side; an op needing one of their qubits, a
       measurement or a reset applies them first (#63).
     - Terminal measurements are sampled sequentially from the canonical form.
       Pauli, Kraus and readout noise run as trajectories.
     - QR and the one-sided Jacobi SVD are Q-Core's own (`linalg.rs`). From 8
       columns up the SVD is QR-preconditioned (Drmač–Veselić): a column-pivoted QR,
       then Jacobi on R†, which converges in about 3.5 sweeps instead of 6.5; column
       norms are updated in closed form within a sweep (#63). `faer`
       documents its results as not portable across platforms and can select FMA
       at run time, and `nalgebra` depends on `matrixmultiply`, which does; both
       conflict with the CPU-independence invariant. QR and Jacobi run on split
       columns (real parts, then imaginary parts) with fixed-order 8-lane sums and an
       AVX2 build without FMA. From 128 columns the Jacobi sweeps run in blocks of 8
       on `rayon` threads: tasks of one step share no column and the block order
       depends only on n, so results do not depend on the thread count (#71). All
       other MPS work is sequential.
     - The user selects the backend (`run_on`/`run_mps`). It is not picked from n,
       because its cost follows entanglement: low-entanglement circuits run 60–1250×
       faster than the state vector at 24–26 qubits, the QFT benchmark 10–1000×
       slower.
   - **Automatic choice is opt-in** (`qcore_rt::run_auto`, Python `method="auto"` /
     `run_auto`, #69; rule in `qcore_sim::auto`, measurements in
     `docs/benchmarks/auto-backend.md`). Defaults stay explicit. The rule: stabilizer
     when every op is Clifford and the noise has no Kraus channel; state vector up to
     20 qubits; up to the default state-vector limit (24), MPS capped at
     χ = 2^(⌊n/2⌋ − 5) with `fail_on_truncation`, and the state vector from the same
     seed if the cap binds; above it, uncapped MPS.
     - The cap follows the measured break-even χ, which doubles per two qubits (32 at
       n = 20, 64 at 22, 128 at 24). A fixed χ_auto fits one n only.
     - The structural bound the issue proposed (product of the operator Schmidt
       ranks of the gates crossing a cut) was dropped: it gives Ising and QFT the
       same bound although Ising stays at χ = 9. The capped run measures χ instead;
       a stopped run cost at most 1.4× the state-vector time at n ≥ 22.
     - A cap that does not bind keeps the same singular values, so the counts always
       equal an explicit run with the reported method and seed. A later version may
       choose differently; the reported method keeps results reproducible.
     - Under gate noise both backends run the circuit once per shot, and a cap that
       first binds after the first shot no longer discards the shots run so far
       (#127): that shot reruns from its own generator state at 1.5 × the cap, and
       so do the remaining shots; a bind at the first shot or at the raised cap still
       falls back to the state vector, and so does a run whose shots cost on average
       more than two shots at the cap (`Σ (χ / cap)³` over the shots so far). Late
       binds on the benchmark circuits peak at 1.04–1.25 × the cap, and a shot near
       the cap measured 0.16–0.52 of a noisy state-vector shot, so below that mean MPS
       stays cheaper. Two looser variants were measured and dropped: a raise to twice
       the cap lost 1.86× at n = 24 on a circuit whose shots need twice the cap (one
       such shot costs more than many state-vector shots), and a share-of-shots limit
       stopped Ising runs whose shots sit just above the cap (χ 33–37 at a cap of 32)
       and lost their 6× gain. The earlier shots ran under a cap that did not bind,
       so the counts still equal an explicit `method="mps"` run. **This changes
       counts per seed** for exactly those runs: 0.6.0 returned state-vector counts,
       now MPS counts (reported as `mps`). Without gate noise nothing changes: with
       terminal measurements the gates run once, and under mid-circuit measurement the
       state vector shares work across shots in its outcome tree while MPS pays per
       shot, so raising the cap there was measured slower (2.8× on a circuit with one
       mid-circuit measurement; `docs/benchmarks/auto-backend.md`, "Late binds under
       noise and mid-circuit measurement").
     - Kraus noise rules out the stabilizer only. Sessions and `estimate` take no
       `"auto"`: a session cannot see its future gates.
4. **Determinism:** every random choice goes through a seeded RNG; the same
   seed gives the same counts for a given Q-Core version and `SimOptions`. Q-Core ships its own xoshiro256** generator
   (`qcore_sim::SeededRng`) instead of `rand_chacha`, so a seed's output can
   never change with a third-party crate upgrade.
5. **Two execution modes:** batch (`run(circuit, shots, seed)`) and an interactive
   `Session` (`qcore_rt::Session`, Python `qcore.Session`) for games and other
   step-by-step programs:
   - `apply(circuit)` queues unitary circuits, so gates from several calls fuse; a
     circuit with measure or reset runs at once and returns its clbits;
   - `measure` and `reset` collapse the state;
   - peeks (`probabilities`, `amplitudes`, `probability(q)`, `expectation`,
     `expectation_labels`, `density_matrix`, `sample`) flush the queue but never collapse the state.

   A session has its own seeded generator. The same seed and the same call sequence
   give the same outcomes; where the queue is flushed changes results only by
   rounding. Errors (circuit size, unbound parameters, qubit range) are returned at
   the call and leave the session unchanged, generator included.

   `apply` takes a circuit of the session's width and returns that circuit's clbits,
   `false` where nothing measured into them. `apply_on(circuit, qubits)` (Python
   `apply(circuit, qubits=[...])`, #116) takes a narrower circuit: circuit qubit `i`
   acts on session qubit `qubits[i]`. It is `apply` of the full-width circuit with
   every op moved (O(ops + n), the state is not touched), so it gives the same
   outcomes per seed as that circuit and noise rules name session qubits. There is no
   clbit map: a session has no classical register, so the result stays the circuit's
   own clbits. A map whose length is not the circuit's width
   (`QubitMapSizeMismatch`), with a repeated qubit (`DuplicateQubit`) or one out of
   range is an error like the others. Narrower circuits are never placed on qubits
   `0..k−1` implicitly.

   `Session::with_noise` (Python `Session(n, seed, noise=model)`) runs a session
   under a `NoiseModel` (decision 11). The session is one trajectory, sampled like one
   shot of the noisy state-vector backend through the public
   `StateVector::run_circuit_with_noise`:
   - every gate it runs gets the model's error, whether queued or inside a circuit
     with measurements, drawn when the gate runs; `measure` gets the error on
     `measure` before it and `reset` the error on `reset` after it (M9);
   - readout errors (of the measured qubit) flip the bits `measure` and `apply`
     report, one draw per measured bit, never the state;
   - peeks show the trajectory's pure state, not the average over trajectories, and
     `sample` adds no readout error.

   A circuit with measurements applied to a fresh noisy session returns exactly the
   bits of one backend shot with the same seed. Without a model, or with an empty one,
   outcomes are bitwise those of a noiseless session.

   `Session::with_mps` (Python `Session(n, seed, method="mps")`) drives a
   matrix-product state instead (decision 3), with or without noise:
   - noisy calls draw like one shot of `MpsBackend`;
   - `probabilities` and `amplitudes` need n ≤ 30, and `sample` needs n ≤ 64 (it
     returns indices);
   - `sample` takes one draw per qubit and shot;
   - `truncation()` returns the state's `TruncationReport`;
   - `Session::expectation_labels` (and `expectation_sparse`, Python `expectation`
     and `expectation_values`) take labels of any width (#126): up to 64 qubits they
     build an `Observable` as before; wider, each label goes to
     `MpsState::expectation_label`, which applies the Pauli letters site by site
     and contracts `⟨ψ|P|ψ⟩` with the same transfer-matrix routine and the same
     term-by-term sum. Both paths give bitwise the same value on the same state
     (`crates/qcore-rt/tests/session_peeks.rs`), so results of at most 64 qubits are
     unchanged and the switch at 65 qubits has no rounding seam.

   With `fail_on_truncation`, a call that would truncate fails and the session is
   restored, generator included. Queued gates that cannot run stay queued.

   `Session::with_stabilizer` (Python `Session(n, seed, method="stabilizer")`) drives
   a stabilizer tableau (decision 3), up to `StabilizerBackend::DEFAULT_MAX_QUBITS`
   (10 000) qubits:
   - `apply` returns `NotClifford` for a circuit with any op that is not Clifford,
     before queueing it, so the session is unchanged; a model with Kraus channels is
     `UnsupportedNoise` when the session is made; noisy calls draw like one shot of
     `StabilizerBackend` (through the public `StabilizerState::run_circuit_with_noise`);
   - `probability(q)` is `(1 − ⟨Z_q⟩)/2` and `expectation` sums ±1/0 per Pauli term:
     exact, O(n²) per term, no draws. `Session::expectation_labels` takes
     `(label, coeff)` pairs, so observables on more than 64 qubits (the `PauliString`
     limit) work here and on MPS sessions; on the other engines it builds an
     `Observable`.
     `Session::expectation_sparse` expands sparse terms to labels and calls it. Python
     `expectation` and `expectation_values` go through it on every engine;
   - `probabilities` and `amplitudes` (n ≤ 30) walk the support `x0 ⊕ span(X parts of
     the stabilizers)` in Gray-code order, each basis state carrying 2^−k and a phase
     in {±1, ±i} from the generator that reaches it; no draws. A tableau has no global
     phase, so the nonzero amplitude with the smallest index is made real and positive;
     `density_matrix` (n ≤ 14) is |ψ⟩⟨ψ| and does not depend on that choice;
   - `sample` (n ≤ 64) measures every qubit symbolically once and draws one
     `next_f64() < 0.5` per shot for each qubit whose outcome is random given the ones
     before it, the draws of measuring a copy qubit by qubit.

   Peeks other than `sample` take no draws on any engine, so they never change later
   outcomes per seed (`crates/qcore-rt/tests/session_peeks.rs`).

   In batch mode, a circuit whose measurements are all terminal (no reset, no op on a qubit
   after it is measured) is simulated once and sampled, with one RNG draw per shot
   (`Backend::run_shots`). Both paths sample the same distribution exactly. Since
   #33, counts for terminal-measurement circuits differ from earlier versions for
   the same seed, which decision 4 allows (same version and `SimOptions`).

   Other circuits (mid-circuit measurement or reset) share work across shots in an
   outcome tree (#100, `crates/qcore-sim/src/branch.rs`) on the state-vector and
   stabilizer backends without gate errors, and on the density matrix with any
   noise model (its gate errors draw nothing):
   - Between two measurements the ops are deterministic, and each measurement (or
     state-vector reset) draws once, so a shot is a walk down a binary tree. A node
     holds the outcome probabilities at one measurement point and, if the segment
     leading to it ran any op and the budget allows, the state there (fused work
     still pending included).
   - A shot draws exactly as the per-shot path does, follows the nodes it finds and
     simulates only from where its path leaves the tree, from a copy of the deepest
     stored state on its path. The per-shot path (`run_ops`) is the same cursor with
     a draw at every stop, so both apply the same kernels in the same order and the
     bits per seed are identical to 0.3.0, shot by shot.
   - One call keeps at most 1 GiB of stored states and nodes (heap parts of the
     fuser queues are not counted). Beyond it, shots replay from a shallower state
     or run on without extending the tree; results never depend on the budget. Peak
     memory can therefore grow by up to 1 GiB over the per-shot path (at the
     state vector's default 24 qubits, from one 256 MiB state to five).
   - Gate-error trajectories on the state vector and stabilizer (Pauli errors are
     drawn per shot before the run, Kraus errors during it) and every MPS circuit
     with mid-circuit measurement keep the per-shot path. Errors on `delay` and
     delay relaxation count as gate errors there, so idle noise stays per shot.
   - `id` is a unitary gate named `"id"` by the noise model (#115): errors on it are
     ordinary gate errors, so it is also the cheap idle hook; Python exposes
     `Circuit.id`.
   - A `delay` without errors is the identity on every path: the cursor skips it
     without flushing fused work, as `run_ops` did before. On the density matrix, a
     `delay` with errors applies its channel in the cursor, as in `run_ops`.
   Timings: `docs/benchmarks/branch-sharing.md`.
6. **Correctness before speed, then measured speed:** state as `Vec<Complex64>`.
   Kernels (`qcore-sim/src/kernels.rs`) work on aligned block pairs of the op's
   highest qubit, which keeps loops branch-free and lets `rayon` split work
   without `unsafe`. `SimOptions` controls, each default on:
   - single-qubit gate fusion;
   - two-qubit block fusion (`fusion.rs`): gates on the same pair merge into one
     4×4 matrix, but the dense kernel runs only for blocks with at least two
     two-qubit gates — a lone `cp` or `cx` keeps its cheap native kernel (QFT
     regressed 2× before this rule);
   - noisy-gate folding on the density matrix (#139,
     `docs/benchmarks/density-matrix-fold.md`): with `fuse` on, a noisy one-qubit
     gate's superoperator (gate and error chain, one 4×4 matrix on `(q, q+n)`) waits
     per qubit and multiplies with the next noisy one-qubit gate on that qubit; a
     noisy two-qubit gate with a numeric 4×4 matrix (`cx`, `cz`, `swap`, two-qubit
     `cp`/`mcp`) and a two-qubit error becomes one 16×16 pass
     `S_err · (U ⊗ U*) · (S_a ⊗ S_b)`, taking the waiting one-qubit superoperators of
     its qubits; anything else on a qubit applies its waiting superoperator first as
     one 4×4 pass. This changes ρ by rounding only (≤ 10⁻¹⁶ measured) and may change
     counts per seed from earlier versions, as decision 4 allows; with `fuse` off
     every op keeps its own passes, bitwise as before;
   - SIMD: the arithmetic loops are compiled a second time with AVX2 and chosen at
     run time. FMA stays off, so the AVX2 build rounds exactly like the scalar one
     and results do not depend on the CPU. `unsafe` is limited to calling those
     `#[target_feature]` functions after the feature check;
   - parallel kernels from 16 qubits (the measured crossover);
   - cache blocking (`blocking.rs`): gates reach the state as queued numeric
     kernels; a run of kernels on qubits below `block_qubits` (default 16, i.e.
     1 MiB chunks) is applied chunk by chunk while each chunk sits in cache.
     Parallel runs keep at least 32 chunks so all threads have work;
   - qubit remapping (parallel runs from 22 qubits, `remap_min_qubits`): a logical →
     physical qubit map; one permutation pass (`kernels::apply_bit_exchange`, at most
     7 qubit pairs per pass) moves the qubits of the next stretch of kernels below the
     chunk when that saves passes, and the identity map is restored before
     measurement, reset and the end. The pass runs in place without `unsafe`: blocks
     that exchange amplitudes only among themselves form groups, and groups go to
     threads. A 4×4 kernel keeps its logical term order under any map.
     Single-threaded and in-cache runs do not gain, so they never remap.
   Every amplitude gets the same arithmetic on any thread count, either build and
   any chunk size or qubit map, and reductions (probabilities, expectation values)
   stay sequential on the identity map, so results never depend on threads, CPU
   features, chunk size or remapping. Fusion changes results only by
   floating-point rounding; a seed therefore reproduces counts exactly for a given
   Q-Core version and `SimOptions`. `tests/kernel_equivalence.rs` checks all modes
   against a naive reference and checks SIMD vs scalar, 1 vs 4 threads and blocked
   (with and without remapping) vs unblocked execution bitwise.
   A run that fails part-way (a `while` loop past its limit, a division by zero)
   applies the kernels still waiting in the blocked run before it returns the error
   (#231), so the state it leaves holds every kernel emitted before the error,
   bitwise as an unblocked run leaves it, and the next run starts from that state.
   Discarding them instead would drop a set that depends on the chunk size and the
   qubit map. Work still pending in the fuser is dropped, which depends on neither.
7. **Parameters are indices with a coefficient:** an angle is a number or
   `coeff × params[index]`. A circuit is a reusable template; `bind` returns a
   numeric copy, and simulating an unbound circuit is an error. Names are left to
   frontends.
8. **Observables are real-weighted Pauli sums** with Qiskit label order (rightmost
   character is qubit 0); expectation values are exact on the state vector.
   `qcore_rt::estimate` / `estimate_on` (Python `qcore.estimate`) estimate them from
   shots instead, as hardware would (#59):
   - terms are grouped greedily in term order: each joins the first group whose
     letters agree with it on every qubit both act on (qubit-wise commuting);
     identity terms are added exactly;
   - each group runs the circuit, a basis change (`h` for X, `sdg` then `h` for Y)
     and a measurement of its qubits, for `shots` shots on any backend;
   - the estimate is the sum of the group means, the standard error
     `sqrt(Σ sample variance / shots)`; at least 2 shots per group;
   - the basis change is made of ordinary gates, so a `NoiseModel` gives it gate
     errors and the measured bits readout errors, as on a device. Nothing in the
     backends or the noise model changed for it;
   - all groups draw from one `SeededRng` in group order, so a seed reproduces the
     estimate. `fixtures/aer/estimator.json` holds each group's exact mean and
     per-shot variance from Aer's density matrix under the same noise;
   - **shot allocation and grouping options** (#125, `estimate_with_options`, Python
     `allocation=` / `grouping=`): `Allocation::Weighted` and `Allocation::Variance`
     take `shots` as the total and split it, at least 2 per group, in proportion to
     each group's `Σ |c_k|` or to its standard deviation from a pilot round (a tenth
     of the shots; one pseudo-shot at the bound `(Σ |c_k|)²` keeps a pilot whose shots
     all agreed from starving its group; pilot and main shots are pooled, all rounds
     from the one stream). `Grouping::LargestFirst` offers terms to the greedy grouping
     by decreasing `|c|`. Measured in `docs/benchmarks/estimator-allocation.md`: the
     pilot split lowers the variance at the same total on every benchmark (0.36–0.99×),
     the `Σ |c|` split can be 1.85× worse near an eigenstate. **Decision:** the defaults
     stay `Equal` and `TermOrder`, so estimates per seed are those of 0.6.0; the
     guide recommends `variance`. **General commuting groups are not implemented:**
     with allocation by variance, qubit-wise groups come within 1.2× of them on H2 and
     beat them on the XXZ ground state and an unstructured Hamiltonian, while each
     group would need a Clifford diagonalisation circuit (more two-qubit gates, more
     error under noise). Revisit with a molecule where they pay off after allocation.

   Terms may also be **sparse** (#117): `(letters, qubits, coeff)` with the `k`-th
   letter on `qubits[k]`, Qiskit's `SparsePauliOp.from_sparse_list` order (the list's
   order, not the reversed dense order). `qcore_ir::sparse_label` expands one to the
   dense label, so a sparse term gives exactly the dense term's value, estimate and
   draws. It is stricter than Qiskit, which zips letters and qubits and takes
   negative Python indices: a length mismatch, a qubit out of range, a repeated or
   negative qubit are errors. `PauliString::from_sparse` / `Observable::from_sparse`
   keep the 64-qubit limit; `Session::expectation_sparse` goes through
   `expectation_labels`, so stabilizer sessions take sparse terms at any width.
   Python takes both forms, mixed, wherever terms are taken, and
   `Session.expectation_values` returns one value per term.
   Expectation values of circuits too wide for a state come from **Pauli propagation**
   (#549, `docs/pauli-propagation.md`, `qcore_rt::pauli_propagation`): a function, not a
   `Backend`, since it has no state to sample. It drops small strings by default, so its
   values are approximate well above rounding; every result therefore carries a
   guaranteed `error_bound` and says when that bound is too loose to tell anything
   (`bound_is_informative`). Results do not depend on the thread count.
9. **Python bindings live outside the Cargo workspace** (`bindings/python`, built
   with maturin) so `cargo test --workspace` never links libpython. Observables
   cross the boundary as lists of `(label, coeff)` or sparse `(letters, qubits,
   coeff)` terms. The distribution is named
   `qcore-sim` because `qcore` is taken on PyPI by an unrelated project; the
   import name stays `qcore`, so the two cannot share an environment. The package
   uses maturin's mixed layout (`python/qcore/`: re-exporting `__init__.py`,
   `__init__.pyi`, `py.typed`, extension `qcore.qcore`) so wheels built from the
   sdist keep the stubs (#60). Q-Core is licensed `MIT OR Apache-2.0`.
   Release artifacts come from `.github/workflows/release.yml` (#65): a `v*` tag
   builds `manylinux_2_28` x86_64 wheels for CPython 3.9–3.14 and the sdist,
   tests them and attaches them to that tag's GitHub release; PyPI upload runs
   only from a manual dispatch on the tag with `publish: true` (trusted
   publishing), since the `pypi` environment has no required reviewers set up
   to gate it.
10. **OpenQASM 3 is the interchange format,** limited to what `qiskit.qasm3.dumps`
    emits for Q-Core's gate set (`qcore-qasm`). Registers are flattened in
    declaration order; anything outside the subset fails with a line and column
    rather than being approximated. Global phase is not carried.
    - `input float[64] name;` declares parameter `k` in declaration order (Qiskit
      declares `circuit.parameters` in its sorted order, so values bind in that
      order). An angle may be an affine form of the parameters (`2*theta - pi/4`,
      `a + b + 1`); products and quotients of parameters are rejected. `Angle::Param`
      holds one `coeff*pk` only, so a gate whose angle has several terms lowers to
      one gate per term (`Rz(a + b) = Rz(a)·Rz(b)`; the same for `rx`, `ry`, `p`,
      `cp`, `ctrl @ p`), parameter terms first, then the constant. No `qcore-ir`
      change. The exporter declares `p0 … p{n-1}`, unused indices included, and
      writes `coeff*pk`.
    - `gate` definitions are inlined at every call. A body sees its own parameters
      and qubits, the constants and the gates defined before it (no recursion). Its
      statements are checked when it is called; an invalid op it produces is
      reported at the outermost call.
    - The gates are those of `stdgates.inc`, plus the built-in `U`. `u1`, `u2` and
      `u3` follow Qiskit's definitions, not the spec's (whose `u2`/`u3` add a
      `gphase` that Qiskit's own gates, and its importer, do not have): `u3 = U`,
      `u2(φ, λ) = U(π/2, φ, λ)`, `u1 = p`, so a controlled `u1`/`u2`/`u3` equals
      Qiskit's `CU1Gate`/`cu2`/`CU3Gate` (checked against Aer, #97). Controlled gates lower to existing ops with no `qcore-ir` change (#91):
      writing a one-qubit gate as `U = V·diag(e^{ia}, e^{ib})·V†`, `ctrl(n) @ U` applies
      `V†` to the target, `Mcp(controls, a)`, `Mcp(controls + target, b)`, then `V` (`Rz`
      gives `a = -θ/2, b = θ/2`; `Rx`, `Ry`, `x`, `y`, `h`, `sx` conjugate it or a
      controlled Z by `H`, `S·H` or `Ry(π/4)`), which is exact, global phase of `U`
      included, up to rounding. One control keeps `cx`/`cz`; a controlled swap is
      `cx · ctrl @ cx · cx`; `U(θ, φ, λ) = P(φ)·Ry(θ)·P(λ)`; `sx = H·S·H`;
      `cu(θ, φ, λ, γ)` adds `p(γ)` on its control. The standard controlled names
      (`cx`, `cy`, `cz`, `ch`, `cp`, `crx`, `cry`, `crz`, `cu`, `ccx`, `cswap`) are
      their base gate with one or two own controls, after any modifier controls.
      `ctrl @` on a defined gate controls every op of its inlined body. Every
      backend runs the result unchanged; the stabilizer backend accepts the
      single-controlled `x`, `y`, `z` and rejects the rest as non-Clifford. Two
      costs were accepted: `to_qasm3` writes the lowered ops rather than `ctrl @ h`
      (same unitary), and a noise model attaches errors to the lowered ops' names
      (`h`, `mcphase`, …), never to `ccx` or `ch`.
    - `Op::Mcp` on three or more qubits exports as `ctrl(n) @ p(λ)`, so every
      Q-Core circuit is exportable.
    - `negctrl @` / `negctrl(n) @` take the same gates and mix with `ctrl @` (controls
      come first, in modifier order): X on each negated control, the controlled op,
      X again. `inv @` reverses the lowered ops and inverts each (`s`↔`sdg`,
      `t`↔`tdg`, angles negated); it applies to custom gates too. `pow(k) @` takes a
      constant integer `k` (`|k| ≤ 2^20`, at most 2^22 ops per call) and repeats the
      body, negative `k` inverting first; `pow(0)` emits nothing. Integer powers,
      `inv` and controls commute, so modifier order never changes the unitary.
      Everything lowers to existing ops, with no new IR gate; the lowered circuit is
      what `to_qasm3` writes back (no modifiers except `ctrl(n) @ p`).
    - Qiskit 2.6 writes no `ctrl @`, `negctrl @`, `inv @` or `pow` modifiers. It
      writes `MCPhaseGate`, `MCXGate` and other controlled gates as `gate`
      definitions over standard gates (`crz`, `cu`, `ccx`, …), which parse as they
      are: `fixtures/aer/m3_qasm_controlled.json` holds that text unmodified with
      Aer state vectors. `fixtures/aer/m3_qasm_modifiers.json` holds Qiskit's own
      affine expressions and Qiskit text whose call lines are rewritten to the
      modifiers, checked against Aer circuits built from `inverse()`, `power()` and
      `ctrl_state`; the Grover fixtures in `m3_qasm_constructs.json` declare
      `mcphase` a basis gate and rewrite its calls to `ctrl(n) @ p(λ)`, so they test
      a multi-controlled phase kept as one op.
    - Qiskit 2.6 mis-exports an `mcphase` whose angle is a parameter expression: the
      definition's body already holds the expression and the call passes it again,
      so the text applies it twice (and two parameters in one angle fail to
      export). Q-Core reads such text as written; the fixtures use bare parameters.
    - An infinite `float[64]` value is the literal `inf` / `-inf` both ways, as
      Qiskit writes `float("inf")`: the IR accepts ±∞ as a float literal or initial
      value and still refuses NaN, which has no literal (395; this amends
      `docs/classical-extensions.md` D1, which refused every non-finite value). In a
      gate angle `inf` reads as a number and the angle is refused as not finite.
    - `to_qasm3` writes one register `c`, except when an expression, a store or a
      `switch` reads a register other than the whole `c` (text with several
      registers that reads one of them whole): then it declares consecutive registers
      `c0`, `c1`, … split at both ends of every register read, so each has a name
      and the text reads back to the same circuit (396). A register read whose
      clbits are not consecutive in order, or that overlaps another, still fails.
11. **Noise is simulated with quantum trajectories on the state vector**
    (`qcore_sim::noise`):
    - A `NoiseModel` holds all-gate slots, one channel after every one-qubit gate
      (Pauli, or a Kraus channel: amplitude damping, phase damping, thermal
      relaxation) and one Pauli channel after every two-qubit gate (`cx`, `cz`,
      `swap`, two-qubit `cp`/`mcp`), rules per gate name and qubits, and a readout
      error on every measured clbit or per qubit.
    - Pauli errors: each shot first samples them from the seeded generator, one draw
      per noisy gate in op order, and inserts them as X/Y/Z gates. The noisy circuit
      then runs on the normal fast path, so memory stays 2^n instead of a density
      matrix's 4^n.
    - Kraus errors depend on the state, so they are sampled during the run. The gates
      queued since the last noisy point run fused. Then one sequential pass computes
      `p_i = ‖K_i ψ‖²`, one draw picks `i`, and `K_i / √p_i` is applied with the
      one-qubit kernel. Results stay independent of the thread count.
    - Models with only Pauli channels keep the pre-sampling path, so their counts per
      seed did not change when Kraus channels were added (#39) or with rules (#66,
      `tests/noise_rules.rs` pins counts from the earlier code on all three backends).
    - Thermal relaxation is amplitude damping with γ = 1 − e^{−t/T1}, followed by
      phase damping with λ = 1 − e^{−2t(1/T2 − 1/(2·T1))}, for T2 ≤ 2·T1. With an
      excited-state population p1 the amplitude damping is generalised (towards |0⟩
      with weight 1 − p1, towards |1⟩ with weight p1), as Qiskit's
      `thermal_relaxation_error(..., excited_state_population)`; p1 = 0 gives the same
      operators as before (#66).
    - Rules (`NoiseModel::with_gate_error`, Python `gates=` / `qubits=`) attach an
      error to named ops (Aer's names, plus `mcphase` for a phase on 3+ qubits,
      `measure`, `reset` and `delay`) and/or exact ordered qubits, as Aer's
      `add_quantum_error` / `add_all_qubit_quantum_error` (#66). Since M9 (#86,
      `docs/noise-parity.md`) an op's errors compose as in Aer: the rules naming its
      exact qubits, in the order added, if there are any; otherwise the slot, then
      the rules without qubits, in the order added. Adjacent Pauli channels fold into
      one when the model is built (one draw), a chain with Kraus channels is sampled
      one channel at a time, and the density matrix multiplies the chain's
      superoperators into one pass. Errors on `measure` act before the measurement,
      on `reset` after it; slots and rules without names never cover them (nor
      `delay`). Pauli
      channels take up to 8 qubits (more is a `NoiseError`); `mcphase` takes Pauli
      errors of its size, Kraus channels stay one- and two-qubit. Ideal errors added
      as rules are ignored, as in Aer; ideal slots are kept (their draws too).
    - Readout errors are all-qubit or per qubit (`with_readout_error_on`, Python
      `add_readout(..., qubits=[q])`), a per-qubit one replacing the all-qubit one
      there; a clbit takes the error of the qubit that wrote it last, and the draws
      stay one per measured clbit in clbit order. Correlated readout errors are left
      out: Aer 0.17.2 never applied them to one-qubit measurements.
    - M9 changed counts per seed only for models in which an op matched several
      errors (a slot and a rule without qubits, or two rules of the same kind),
      Python models that call an `add_*` twice without `gates`, and models with
      ideal rules; `tests/noise_rules.rs` pins counts of the earlier code for models
      without overlapping errors on all four backends.
    - Two-qubit Kraus channels (`TwoQubitKrausChannel`, 4×4 operators in Qiskit's
      order `x0 + 2·x1`, or the product of two one-qubit channels) are sampled from
      the state like one-qubit ones: one sequential pass for `‖K_i ψ‖²`, one draw,
      then `K_i / √p_i` with the 4×4 kernel. The MPS backend brings the qubits
      together by swaps and reads the probabilities from the two-site tensor (#66).
    - `NoiseModel::kraus_for(op)` (crate-internal) returns any gate's error as Kraus
      operators, Pauli channels included, for the DensityMatrix backend (M8). The
      public constructors and the slots kept their behaviour, so this was additive.
    - `Op::Delay { qubit, duration }` (#98) is the identity on every backend and
      skipped before fusion, so delays without errors change no result and no draw.
      Errors attach to it by the name `delay`, and
      `NoiseModel::with_delay_relaxation` (with `with_dt` for `dt` durations) adds
      thermal relaxation over its duration after them, as Aer's
      `RelaxationNoisePass`; no idle error is inserted automatically, as in Aer
      (`docs/noise-parity.md`, "After M9").
    - Readout errors flip the recorded bit, not the state, as in Aer.
    - With readout errors only and terminal measurements, the circuit is still
      simulated once and sampled.
    - Interactive sessions take the same model and draw their errors in the same
      order as one shot (decision 5, #48).
    - Conventions follow Qiskit: `depolarizing(p)` gives each non-identity Pauli
      p / 4^n, and in Pauli labels the rightmost character acts on the gate's first
      qubit. `fixtures/aer/m5_noise.json` checks them against Aer's density matrix.
12. **The C ABI is a second place where `unsafe` is allowed** (`bindings/c`, M31, #465,
    `docs/c-abi.md` D6), apart from the AVX2 calls of decision 6. It stays in the
    exported functions and in `raw`, which turns the caller's pointers into checked
    wrappers; every block states why it is sound (denied by lint otherwise), and
    `crates/` gains none.

## Milestones

| Stage | Scope | Done when | Status |
|---|---|---|---|
| M0 | IR, StateVector, 1- and 2-qubit gates, measure, seed | Bell/GHZ amplitudes match analytic values; norm preserved (property tests) | Done — #1, PR #2 |
| M1 | Algorithms: DJ, BV, QFT, Grover | State vectors match Qiskit Aer fixtures within 1e-10 | Done — #3, PR #4 |
| M2 | Parametric gates, Pauli expectation values, PyO3 bindings | A small QAOA circuit runs from Python and matches Aer | Done — #7, PR #8 |
| M3 | OpenQASM 3 subset parser, benchmark vs Aer | Circuits exported from Qiskit run on Q-Core | Done — #9; `input`, `gate`, `ctrl @` — #45; affine angles, `negctrl`/`inv`/`pow` — #73; controlled forms of every gate, Qiskit's `mcphase` definitions — #91 |
| M4 | Session API: apply / measure / peek | A game-style loop runs from Python, reproducible per seed | Done — #35; noise — #48; stabilizer sessions — #109 |
| M5 | Noise: Pauli and Kraus (T1/T2) channels after gates, readout error (trajectories) | Noisy counts match Aer's density-matrix probabilities within 5σ | Done — #37, #39 |
| M6 | Stabilizer backend for Clifford circuits | Pauli expectations match Qiskit's `StabilizerState` exactly up to 60 qubits; agrees with the state vector | Done — #41 |
| M7 | MPS backend (any gate, low-entanglement circuits beyond 30 qubits) | Agrees with the state vector within 1e-12 without truncation; matches Aer's `matrix_product_state` at larger n; reports discarded weight | Done — design #44, implementation #51 |
| M8 | DensityMatrix backend: exact mixed states, every `NoiseModel` channel applied as a channel (no trajectories), up to 14 qubits | Noisy probabilities and Pauli expectations match Aer's `density_matrix` method within 1e-10 on the M5 noise circuits; noiseless runs equal \|ψ⟩⟨ψ\| from the state vector within 1e-12; ρ stays Hermitian with trace 1; counts per seed are reproducible; available from `run`, `Session` and Python | Done — design #74, implementation #78 (milestone defined in #57) |
| M9 | Noise-model parity with Qiskit Aer: errors on the same gate compose in the order added, errors on `measure` and `reset`, per-qubit readout errors, gate errors on multi-controlled phases on three or more qubits | A `NoiseModel` built with the same calls as an Aer `NoiseModel` matches Aer's `density_matrix` method within 1e-10 on the density-matrix backend and within 5σ on the trajectory backends, with no precedence emulation in the fixture generator; counts per seed change only for the models the design names | Done — design #84, implementation #86 (`docs/noise-parity.md`) |
| M10 | Scale for algorithms and large simulations: estimator shot allocation by variance and better term grouping; MPS expectations of observables wider than 64 qubits; `run_auto` keeps the MPS work when the bond cap binds under noise or mid-circuit measurement | The estimator has a lower empirical variance than the equal split at the same total shots on a benchmark set and stays within 5σ of the exact value; MPS expectations of more than 64 qubits match the stabilizer and analytic values within 1e-12, with results of at most 64 qubits unchanged; the time `run_auto` wastes is measured before and after, and its counts still equal an explicit run with the reported method; every change of counts per seed is recorded as a decision | Done — estimator #125 (PR #131), wide MPS observables #126 (PR #130), `run_auto` #127 (PR #132: late binds under gate noise keep the MPS shots; without gate noise the rule is unchanged, since raising the cap there was measured slower) (defined in #128) |
| M11 | Classical feed-forward (dynamic circuits): ops conditioned on measured clbits in the IR, on every backend, in the OpenQASM 3 subset (`if`/`else` on a clbit or a register compared to an integer) and in Python; `while`, `for`, `switch` and classical arithmetic stay out | Teleportation, repeat-until-success and a three-qubit bit-flip code with syndrome correction, noiseless and noisy, match Aer's `density_matrix` method within 1e-10 on the density-matrix backend and within 5σ on the trajectory backends; counts per seed of circuits without a condition are unchanged; conditioned runs stay bitwise independent of the thread count, fusion, blocking and remapping | Done — design #145 (PR #148, `docs/dynamic-circuits.md`), fixture #149 (PR #150), IR and backends #151 (PR #154), `outcome_average`, QASM parser and fixture tests #152 (PR #155), `to_qasm3` and Python #153 (defined in #146) |
| M12 | Classical control flow: `while` (clbit or register compared to an integer, with an iteration limit), `for` over a constant integer range, `switch` on a register value, and `break` / `continue`, in the IR, on every backend, in the OpenQASM 3 subset and in Python; the `for` loop variable, classical arithmetic, expressions beyond M11's, classical variables (`Store`/`Var`) and a register shared across `Session::apply` calls stay out | Repeat-until-success as `while`, repeated bit-flip syndrome rounds as `for` and a `switch` syndrome decoder, noiseless and noisy, match Aer's `density_matrix` method within 1e-10 on the density-matrix backend (for `while`, against a reference whose residual looping probability is recorded) and within 5σ on the trajectory backends; counts per seed of circuits without loops or switches are unchanged; control-flow runs stay bitwise independent of the thread count, fusion, blocking and remapping | Done — design #163 (PR #164, `docs/control-flow.md`), fixture #165 (PR #166), IR and backends #167 (PR #168), QASM parser, `OutcomeAverage::dropped` and fixture tests #169 (PR #170), `to_qasm3` and Python #171 (PR #172) (defined in #161) |
| M13 | Variational and time-evolution algorithms: gradients of an expectation value with respect to circuit parameters (exact adjoint differentiation on the state vector, parameter-shift on the estimator), first- and second-order Trotter circuits for e^{-iHt} from an `Observable`, quantum phase estimation in `qcore-algo`, a small VQE example, and the Python API for them; a general optimizer library, gradient methods specific to noisy runs and chemistry integrations stay out | Gradients match analytic values within 1e-12 and gradients built in the fixture generator from Aer's exact expectation values (Qiskit 2.6 ships no gradient module) within 1e-10, shot-based gradients within 5σ; Trotter circuits match the state of Qiskit's `PauliEvolutionGate` with `LieTrotter` / `SuzukiTrotter` within 1e-10; the QPE output distribution matches Aer within 5σ; counts per seed of existing circuits are unchanged | Done — design #179 (PR #180, `docs/variational.md`), fixture #181 (PR #182), gradients #183 (PR #184), Trotter, controlled circuits and phase estimation #185 (PR #186), Python and the VQE example #187 (PR #188) (defined in #177) |
| M14 | Optimizers for variational algorithms: gradient descent with momentum, Adam, L-BFGS with a line search and SPSA behind one `Optimizer` interface over a cost function returning `(value, gradient)`, a seeded RNG for SPSA, a result record with the history, the VQE example moved onto the library, and the Python API; natural gradients and Hessians, new gradient backends, bounds and constraints, and global optimizers stay out | Each optimizer reaches the analytic minimum of convex quadratics and Rosenbrock within a stated tolerance and the VQE example's ground energy within 1e-6 (exact gradients) or 5σ (SPSA, shots); results per seed are identical across runs and thread counts; counts per seed of existing circuits are unchanged | Done — proposal #193 (PR #194), design #195 (PR #196, `docs/optimizers.md`), library #197 (PR #198), Python and VQE example #199 (PR #200) (defined in #193) |
| M15 | Classical variables and expressions in dynamic circuits: typed variables (`bool`, `uint[n]`) declared with an initial value and assigned by a `Store` op from an expression over clbits, registers, variables and literals; bit, logical, comparison, shift and `uint` arithmetic operators as far as the pinned Qiskit `expr` module offers them; `if`, `while` and `switch` conditions over expressions; in the IR, on every backend, in the OpenQASM 3 subset and in Python; a register or variable shared across `Session::apply` calls, floating-point and angle variables, loop variables in gate angles, `duration` and `stretch`, measurement into a variable, and the `for` loop variable in expressions (Qiskit 2.6.2 has no such expression) stay out | Circuits that use variables (a running parity, a counter-driven `while`, a syndrome decoder that stores its decision) match Aer where Aer supports the instruction, otherwise analytic references, within 1e-10 on the density-matrix backend and 5σ on the trajectory backends; counts per seed of circuits without variables are unchanged; runs with variables stay bitwise independent of the thread count, fusion, blocking and remapping | Done — proposal #205, design #207 (PR #208, `docs/classical-variables.md`), Aer fixture #211 (PR #212), IR #213 (PR #214), execution #215 (PR #216), OpenQASM 3 parse and export #217 (PR #218), Python #219 (PR #220), close-out #221 (defined in #205) |
| M16 | Classical state shared across `Session` calls: a classical register and M15 variables (`bool`, `uint[n]`) owned by the session and kept across `apply` / `apply_on` calls, written by measurements and `Store`, read by `if` / `while` / `switch` conditions, readable and settable between calls; on every session engine (state vector, MPS, density matrix, stabilizer), with and without noise, and in Python; floating-point, angle and signed `int` variables, measurement directly into a variable, `Index` expressions and bit slicing, variables scoped to a block, the `for` loop variable in expressions, and any change to `run` / `run_on` or the OpenQASM 3 subset stay out | A circuit split across several `apply` calls with shared state gives the same outcomes, register, variables and state bit for bit per seed as the whole circuit applied in one call, on every engine, noiseless with fusion off (and on the density matrix with gate noise only), including conditioned, looping and variable-using circuits; with fusion on the state agrees within 1e-12 and the outcomes per seed agree on the test set; under noise the outcome distribution matches the whole circuit's within 5σ on the trajectory engines (a split run cannot take the whole circuit's draws in the same order, design D5); counts and outcomes per seed of existing circuits and of sessions that do not share state are unchanged; runs with shared state stay bitwise independent of the thread count, blocking and remapping | Done — proposal #225 (PR #226), design #227 (PR #228, `docs/session-state.md`), Rust engine entries and `Session` API #229 (PR #230), Python, guide and example #233 (PR #234), fixes found on the way #231 (PR #232) and #235 (PR #236), close-out #237 (defined in #225) |
| M17 | Reference algorithm library in `qcore-algo`: Simon's algorithm (oracle builder, distribution, recovery of the hidden string), amplitude estimation (QPE-based and one without phase estimation), order finding and Shor's algorithm for small N (controlled modular multiplication, continued-fraction post-processing), and the Python API, examples and guide page for them; HHL, chemistry Hamiltonians, noise-specific error mitigation, new backends and any change to the IR stay out | Output distributions match analytic values within 1e-12; Simon and amplitude estimation also match Aer fixtures within 1e-10 and shot-based results stay within 5σ; Shor factors 15, 21 and 35 with the analytic success probability; counts per seed of existing circuits are unchanged; new circuits stay bitwise independent of the thread count, fusion, blocking and remapping | Done — proposal #241 (PR #242), design #243 (PR #244, `docs/algorithms.md`), `phase_estimation_powers_from` #245 (PR #246), Simon #247 (PR #251), amplitude estimation #248 (PR #252), order finding and Shor #249 (PR #250), Python, guide and examples #253 (PR #254), close-out #255 (defined in #241) |
| M18 | First game consumer: a Godot binding (GDExtension, Rust, own manifest outside the workspace like `bindings/python`) exposing the `Session` operations (apply gates, measure, peek, seed) to GDScript, one playable circuit puzzle in `examples/godot-puzzle/` where the player places gates on a few qubits to reach a target outcome distribution, and a guide page; a Unity or C ABI binding, WASM, any change to the IR or the backends, noise-driven game mechanics, multiplayer and replay tooling, and game frame-rate claims stay out | Amplitudes and counts through the binding equal the Rust API bit for bit for the same seed; the puzzle runs in Godot with at least three levels and a win check computed from exact probabilities, not sampled counts; counts per seed of existing circuits are unchanged; no new dependency enters the workspace (the binding's dependencies stay in its own manifest and the choice of `gdext` is recorded as a decision) | Done — proposal #259 (PR #260), design #261 (PR #262, `docs/godot-puzzle.md`), `qcore-game` #263 (PR #264), Godot extension #265 (PR #266), Godot project and headless check #267 (PR #268), guide and close-out #269 (defined in #259); no person has played the window yet (see the first follow-up) |
| M19 | Quantum director for games: `qcore-director`, a game-agnostic crate that turns seeded `Session` runs into decisions a game consumes: enemy intent (one intent qubit per enemy, nudged by gates from game events and measured when the enemy decides), correlated world and event generation (entangled qubits), loot and chance from correlated probabilities, and a state that replays from a seed plus an event list for network sync and cheat checks, exposed to GDScript through the Godot extension; the playable roguelike (M20), noise-driven mechanics, a Unity or C ABI binding, any change to the IR or the backends and any rendering or frame-rate claim stay out | Decision distributions match analytic values within 1e-12; the same seed and the same event list give the same decisions bitwise on every thread count and a replayed run equals the original; counts per seed of existing circuits are unchanged; no new external dependency enters the workspace | Done — proposal #271 (PR #272), design #273 (PR #274), slices #275/#276 (stream seeds and prepare_distribution), #277/#278 (intent and packs), #279/#280 (world and loot), #281/#282 (Director and replay log), #283/#284 (QCoreDirector), #285 (guide and close-out) |
| M20 | A playable dungeon game run by the quantum director: a small top-down 2D roguelike in Godot 4 (a few floors, a player with health and a simple attack, a handful of enemy types, items and loot, a win and a lose condition, placeholder art) in a new project under `examples/` on the existing extension; the director decides every enemy's intent (`decide`, `decide_pack`), generates each floor's conditions (`generate_world`) and rolls loot with luck from the world (`roll_loot`), and the run keeps its log with a debug key that replays it; the event angles and `LOOT_ANGLE` are tuned by play; a release or store build, networking code, real art and sound, save games, a Unity or C ABI binding, any change to the IR or the backends and any rendering or frame-rate claim stay out | The game plays from the first floor to a win or a loss and a human play-test result is recorded in the design record; a scripted headless run gives the same events and decisions for the same seed, its log replays with no mismatch and a tampered log is rejected at the right line; changes to the angle constants carry measured reasons and counts per seed of existing circuits are unchanged; no new external dependency enters the workspace | Done — proposal #287 (PR #288), design #289 (PR #290, `docs/dungeon.md`), slices #291/#299 (`QCoreDirector.stream_seed`), #292/#300 (skeleton, map, player), #293/#301 (enemies and decisions), #294/#302 (floors, world, loot), #295/#303 (view and overlays), #296/#304 (run file and replay), #297/#305 (play-test and tuning: four recorded runs, magnitudes and pack strength tuned, the crate's angle table and `LOOT_ANGLE` kept), #298/#306 (guide and close-out) |
| M21 | Classical variables beyond M15 and M16, as far as Qiskit 2.6.2 defines them: `float[64]` variables (declaration, `Store`, float literals, `+ - * /`, comparisons, unary minus on `Float` as Qiskit allows it, casts between `uint[n]`, `float[64]` and `bool`), `Index` expressions (one bit of a register or a `uint` variable, constant or expression index), and the `for` loop variable in affine gate angles (`ry(0.1 + 0.3*i)`); in the IR, on every backend, in `Session` shared state, in the OpenQASM 3 subset and in Python; signed `int` and `angle` variables (no Qiskit type), `float` variables in gate angles and the loop variable in expressions (Qiskit refuses both), bit slicing, `input` / `output` variables beyond angle parameters (needs its own value-binding decision), measurement into a variable, block-scoped variables, `Session::measure` / `reset` writing into the shared register (declined in M16) and `duration` / `stretch` stay out | Circuits with `float` variables, unary minus and `Index` match the fixture generator's independent evaluator with Aer's `density_matrix` method for the quantum segments (Aer 0.17.2 runs neither) within 1e-10 on the density-matrix backend and 5σ on the trajectory backends, noiseless and noisy; circuits with the loop variable in gate angles match Aer's `density_matrix` method within 1e-10 and its counts within 5σ; the parser reads `qasm3.dumps` text of every fixture case unmodified and `to_qasm3` round-trips it; float evaluation is bitwise independent of the thread count, fusion, blocking, remapping and the SIMD build; shared session state carries the new types with M16's split-equals-whole guarantee; counts per seed of existing circuits are unchanged | Done — proposal #313 (PR #316), design #319 (PR #322, `docs/classical-extensions.md`), slices #327/#330 (fixture), #332/#334 (float, `Negate`, `Index`), #336/#339 (`Angle::Loop`), #341/#342 (OpenQASM 3), #343/#344 (Python and guide), #345 (close-out) |
| M22 | Optimizers beyond M14: Nelder–Mead behind the `Optimizer` trait (SciPy's algorithm, standard and adaptive coefficients); box bounds by projection for gradient descent, Adam, SPSA and Nelder–Mead (L-BFGS refuses bounds); a strong-Wolfe line search for L-BFGS as an option beside the Armijo default; SPSA gain calibration and resampling, off by default; the Python API and the guide page; COBYLA and general constraints, CMA-ES and population optimizers, adaptive shot schedules and automatic choice of the gradient method, L-BFGS-B, natural gradients and Hessians stay out | Nelder–Mead matches SciPy's `minimize(method="Nelder-Mead")` iterate for iterate within 1e-12 on quadratics, Rosenbrock and a bounded case (SciPy fixtures from the generator); L-BFGS with strong Wolfe satisfies both conditions at every accepted step, matches SciPy's `line_search` step lengths within 1e-12 and reaches the Rosenbrock minimum within 1e-6; projected gradient descent, Adam and SPSA reach the analytic minimum of bounded quadratics and never leave the box; SPSA calibration gives Spall's analytic gain within 1e-12, resampling lowers the gradient-estimate variance by `1/r` within 5σ, and the VQE example's SPSA run stays within 5σ of the ground energy; default options give every existing optimizer the same result bit for bit, results per seed are identical across runs and thread counts, and counts per seed of existing circuits are unchanged | Done — proposal #311 (PR #314), design #317 (PR #320, `docs/optimizer-extensions.md`), slices #323/#325 (SciPy fixtures), #350/#351 (bounds), #353/#357 (Nelder–Mead), #354/#355 (strong Wolfe), #352/#356 (SPSA calibration and resampling), #358/#359 (Python, VQE example, guide), #360 (close-out) |
| M23 | Second-order gradients and higher-accuracy time evolution: the exact Hessian of an expectation value on the state vector (parameter-shift on the adjoint gradient) and the four-term parameter-shift Hessian on the estimator, the Fubini–Study metric tensor (quantum geometric tensor) exact on the state vector with a regularised natural-gradient direction, Suzuki product formulas of order 4 and above, iterative phase estimation as a dynamic circuit (mid-circuit measurement, reset and phase corrections conditioned on earlier bits), and the Python API, guide section and an example for them; gradients on MPS or stabilizer backends or through measurements and control flow, noise-specific gradient methods, a global phase in the IR, chemistry Hamiltonians, Bayesian phase estimation and an optimizer that consumes the metric or the Hessian (the optimizer track, M22) stay out | Hessians and metric tensors match analytic values within 1e-12 and references built in the fixture generator from Aer's exact `statevector` expectation values and states (Qiskit 2.6 ships no gradient or QFI module) within 1e-10, shot-based Hessians within 5σ; order-4 Suzuki circuits match the state of Qiskit's `PauliEvolutionGate` with `SuzukiTrotter(order=4)` within 1e-10 and their error falls as `1/steps^4`; the iterative phase estimation distribution matches the same algorithm built with Qiskit `if_test` on Aer's `density_matrix` method within 1e-10 on the density-matrix backend and within 5σ on the trajectory backends; counts per seed of existing circuits are unchanged and new computations stay bitwise independent of the thread count, fusion, blocking and remapping | Done — proposal #312 (PR #315), design #318 (PR #321, `docs/variational-extensions.md`), slices #324/#329 (fixture), #331/#335 (Hessians, metric tensor, natural gradient), #333/#340 (Suzuki orders, iterative phase estimation), #337/#338 (Python, guide, example), #347 (close-out) |
| M24 | Natural-gradient and Newton optimizers: optional `metric` and `hessian` fields in `Evaluation` (the `Optimizer` trait unchanged); quantum natural gradient behind the trait (`(g + εI)⁻¹ ∇f` steps, fixed step or Armijo, no bounds by the owner's decision in #368); damped Newton (`(H + λI) p = −∇f`, `λ` grown until Cholesky succeeds, Armijo step, no bounds); the Python API, the natural-gradient and VQE examples on the library, and the guide page; shot-based metrics and QN-SPSA, trust-region and Newton-CG methods, metrics and Hessians on MPS or through measurements and control flow, metric-aware Adam, metric approximations and L-BFGS-B stay out | QNG with a fixed step reproduces today's natural-gradient example bit for bit and beats gradient descent in steps at the same `η`; Armijo steps satisfy the Armijo condition (the bounded-run criterion dropped with QNG's bounds, #368); damped Newton solves a convex quadratic in one step within 1e-12, reaches the Rosenbrock minimum within 1e-6, escapes the saddle of an indefinite function and converges quadratically near the minimum, and its VQE run reaches the ground energy within 1e-6; a cost that omits the metric or Hessian fails before the first step; default options give every existing optimizer the same result bit for bit, results are identical across runs and thread counts, and counts per seed of existing circuits are unchanged | Done — proposal #366 (PR #367), design #368 (PR #369, `docs/natural-gradient-newton.md`), slices #370/#371 (`Evaluation` fields, `metric_evaluation`, shared Cholesky), #372/#373 (`Qng`), #374/#375 (`Newton`), #376/#377 (Python, examples, guide), #378 (close-out) |
| M25 | Newton-CG, trust-region and L-BFGS-B optimizers: Newton-CG (truncated CG on the Hessian from `Evaluation::hessian`, Wolfe line search), trust-region Newton-CG (Steihaug CG, SciPy's radius update, no line search) and L-BFGS-B (box bounds through M22's `Bounds`, the first bounded quasi-Newton method) behind the `Optimizer` trait; SciPy 1.15.3 fixtures, the Python API, VQE example runs and the guide's Optimizers section; trust-exact and trust-krylov, a cost signature that receives a request (#368), QN-SPSA, shot-based metrics, adaptive shot schedules and automatic gradient-method choice (the next optimizer milestone), COBYLA, general constraints and CMA-ES (the one after), metric-aware Adam, metric approximations and bounds for QNG and Newton stay out | trust-ncg matches SciPy's `minimize(method="trust-ncg")` iterate for iterate within 1e-12 on a quadratic, Rosenbrock and an indefinite case; Newton-CG and L-BFGS-B match SciPy's iterates within the tolerance the design fixes and at least its final points within 1e-8; both Newton-CG methods escape the saddle of `x² − y² + y⁴`; L-BFGS-B never evaluates outside the box and reaches bounded quadratic minima within 1e-8; the VQE trust-region and bounded L-BFGS-B runs reach the ground energy within 1e-6; a cost without a Hessian fails before the first step; default options give every existing optimizer the same result bit for bit, results are identical across runs and thread counts, and counts per seed of existing circuits are unchanged | Done — proposal #383 (PR #385), design #386 (PR #389, `docs/newton-cg-lbfgsb.md`), slices #393/#394 (SciPy fixtures), #402/#405 (`dcsrch`, Hessian–vector product, `StepTolerance`), #406/#410 (`TrustNcg`), #409/#412 (`NewtonCg`), #413/#414 (`LbfgsB`), #415/#417 (Python, VQE examples, guide), #419 (close-out) |
| M26 | Noise in the games, a puzzle campaign and a dungeon rebalance: about twelve circuit-puzzle levels in chapters in `qcore-game` (the four existing ones unchanged), noisy levels whose win check runs on the density matrix with the level's `NoiseModel` (exact probabilities, no draws), level select and a noise indicator in `examples/godot-puzzle`, and the puzzle window's first human play; an optional decoherence strength on the director's intent decisions, driven by a new world factor and logged for `replay`; the dungeon's pack strength retuned under the copying coupling (#307) and the Brute fight at attack 1 made winnable, in the game's data with `RULES_VERSION` bumped; a C ABI or Unity binding (the next game-track milestone), WebAssembly, a CI job for the Godot binding, a compact binary replay log, a separate cross-platform RNG and replay library, quantum-inspired classical generators (Wave Function Collapse), real art and sound, macOS and Windows testing and any change to the IR or the backends stay out | Every shipped level has a reference solution that `cargo test` places and evaluates, and the four existing levels give the same results bit for bit; noisy win checks match a dense `Σ K ρ K†` or closed-form reference within 1e-12, the reference solution of each noisy level wins and a circuit that is correct only without noise loses; decoherence at strength 0 gives the same decisions per seed as today, other strengths match the analytic intent distribution within 1e-12, decisions are identical on every thread count, and a log with decoherence replays while a tampered one is rejected at its line; the dungeon's headless check passes on the new rules and every tuning change carries a measured reason; human play of the puzzle window and at least three dungeon runs is recorded; counts per seed of existing circuits are unchanged and no new external dependency enters the workspace | Done — proposal #382 (PR #384), design #387 (PR #388, `docs/game-noise.md`), slices #390/#399 (campaign, noisy levels and `chapters()` in `qcore-game`), #403/#404 (puzzle binding and window: `chapters()`, `level_info` chapter and noise, noisy `measure`, chapter level list and noise line, headless check), #407/#408/#411 (decoherence on the director's intent decisions and packs, the `decoherence` log line and replay, `QCoreDirector.set_decoherence`), #416/#418 (dungeon rules 2: the `storm` factor with decoherence 0.4, both pack strengths 0.5 → 0.7 from the measured agreement, the Brute at 5 HP / 2 damage, re-pinned headless check), #421/#422 (play-test: the owner played the dungeon on rules 2 and found later floors too hard, so rules 3 heal 3 HP on the stairs; the owner skipped the puzzle window, so its human play, an exit criterion, is not met), #424 (guide pages and close-out) |
| M27 | Shot-aware optimization: a cost that receives a request (which parts — value, gradient, metric, Hessian — and how many shots, per evaluation and per gradient component; M24 owner decision 5) with every existing optimizer moved onto it, shot accounting in `Evaluation` and `OptimizeResult`, QN-SPSA (Gacon et al. 2021, on `Spsa` with a fidelity entry point), iCANS (Kübler et al. 2020) and Rosalin (Arrasmith et al. 2020, with a term-sampling estimator) behind the `Optimizer` trait; the Python API, shot-based VQE example runs and the guide's Optimizers section; shot-based and block-diagonal metrics and automatic gradient-method choice (the next optimizer milestone), COBYLA, general constraints and CMA-ES (the one after), shot-adaptive variants of other optimizers and requests on MPS or through measurements and control flow stay out | With default options and a cost that ignores the request every existing optimizer gives the same result bit for bit and rejected line-search trials request the value only; QN-SPSA's step matches the paper's formulas within 1e-12 for given perturbations and its fidelities the analytic overlap; iCANS's shot allocation matches the paper's rule within 1e-12; Rosalin's term sampler is unbiased with the analytic variance; the shot-based VQE runs reach the ground energy within the design's tolerance, iCANS with fewer shots than fixed-shot gradient descent, Rosalin's shots recorded against iCANS; reported shot counts are exact; results are identical per seed, across runs and thread counts; counts per seed of existing circuits are unchanged and no new external dependency enters the workspace or the fixture environment | Done — proposal #427 (PR #428), design #429 (PR #430, `docs/shot-aware-optimization.md`), slices #431/#432 (request, shot accounting), #433/#434 (term sampling, per-component shift, fidelity, request-aware costs), #435/#437 (`Icans`, Rosalin), #436/#438 (`QnSpsa`, Jacobi eigensolver), #439/#440 (Python, examples, guide), #441 (close-out) |
| M28 | Shot-based and block-diagonal metrics for QNG: the full metric from shots by the parameter-shift rule on the fidelity (Mari et al. 2021), block-diagonal and diagonal approximations exact and from shots (Stokes et al. 2020), metric shots in `Request` and in the shot accounting, a regularisation for sampled metrics, the Python API, VQE example runs and the guide's Optimizers section; automatic gradient-method choice, COBYLA, general constraints and CMA-ES, metrics on MPS or through measurements and control flow, and shot-adaptive variants of other optimizers stay out | The fidelity-shift metric with exact fidelities and the exact block-diagonal and diagonal metrics equal the corresponding entries of `metric_tensor` within 1e-12; shot-based metrics are unbiased within their standard errors; QNG from shots reaches the VQE ground energy within the design's tolerance with shot totals recorded; default options give every existing optimizer the same result bit for bit, reported shot counts are exact, results are identical per seed and thread count, counts per seed of existing circuits are unchanged and no new external dependency enters the workspace or the fixture environment | Done — proposal #445 (PR #446), design #447 (PR #448, `docs/shot-based-metrics.md`), slices #449/#450 (metrics), #451/#452 (request, costs, `Qng`), #453/#454 (Python, examples, guide), #455 (close-out) |
| M29 | COBYLA and inequality constraints: `Cobyla` behind the `Optimizer` trait (Powell's linear-approximation trust-region method, pinned against SciPy 1.15.3 `minimize(method="COBYLA")`), a `Constraints` type for inequality constraints `g(x) >= 0` beside `Bounds` that only COBYLA accepts (equality constraints as two inequalities, constraint functions classical and without shot accounting), the Python API, constrained VQE example runs and the guide's Optimizers section; CMA-ES and population optimizers (M30), constrained gradient methods, constraints on other optimizers, constraint functions that evaluate circuits, COBYQA and BOBYQA, automatic gradient-method choice, and metrics on MPS or through measurements and control flow stay out | COBYLA matches SciPy's iterates within 1e-10 on quadratics, Rosenbrock and a constrained case over the stretch where SciPy's own run is stable under rounding, and its final point within 1e-8 on runs stable to the end; a converged result never violates a constraint beyond the design's tolerance, any other result reports its violation; it reaches the analytic constrained minimum of a quadratic within 1e-6; the constrained VQE run reaches the constrained minimum within 1e-6; default options give every existing optimizer the same result bit for bit, results are identical per seed and thread count, counts per seed of existing circuits are unchanged and no new external dependency enters the workspace or the fixture environment | Done — proposal #459 (PR #460), design #461 (PR #467, `docs/cobyla-constraints.md`), slices #471/#473 (SciPy fixture), #478/#479 (`Cobyla`, `Constraints`), #480/#481 (Python, examples, guide), #482 (close-out) |
| M30 | CMA-ES: `CmaEs` behind the `Optimizer` trait (Hansen's tutorial, arXiv:1604.00772, with its default parameters and negative weights), box bounds by a penalty that never evaluates outside the box, the Python API, exact and shot-based VQE example runs and the guide's Optimizers section; other population methods, restarts with a growing population, noise handling that re-evaluates points or adapts shots, a shot budget, parallel evaluation, diagonal and limited-memory variants, general constraints and mixed-integer parameters stay out | `CmaEs` matches an independent NumPy reference within 1e-10 over whole runs, and that reference matches pycma's `purecma` update on the same points; it reaches analytic minima, on a face and in a corner of a box included, and the VQE ground energy within 1e-6; no evaluated point leaves the box; default options give every existing optimizer the same result bit for bit, results are identical per seed and thread count, counts per seed of existing circuits are unchanged and no new external dependency enters the workspace | Done — design #492 (PR #493, `docs/cma-es.md`), slices #494/#495 (reference fixture), #496/#497 (`CmaEs`), #498/#499 (Python, examples, guide), #500 (close-out) |
| M31 | C ABI binding for games: `bindings/c` (own manifest outside the workspace like the other bindings), a shared library and a committed `qcore.h` over the `Session` and `Director` operations the Godot extension offers; opaque handles created and freed by the library, every other output in caller-owned buffers, status codes with a per-thread message, panics caught at the boundary, a C example and a guide page; Unity itself (a later milestone), the circuit puzzle, OpenQASM input, `run` / `Counts`, noise and the other engines, callbacks, prebuilt binaries, an ABI promise across versions, WebAssembly, a CI job for the binding and any change to the IR, the backends or the Godot binding stay out | Every result through the C functions equals the Rust API bit for bit for the same seed and calls, and director logs replay in both directions; a C program built against the committed header prints the same bits and runs clean under AddressSanitizer; null, invalid UTF-8, wrong lengths and short buffers return errors without using up a random draw, and a forced panic returns its status while the process goes on; the header check fails on a changed signature; `crates/` gains no `unsafe`, counts per seed of existing circuits are unchanged and no new external dependency enters the workspace | Done — proposal #463 (PR #464), design #465 (PR #466, `docs/c-abi.md`), slices #470/#472 (crate, `Session` functions, header), #474/#475 (`Director` functions, replay), #476 (C example, guide and close-out) |
| M32 | WebAssembly binding and a browser dungeon: `bindings/wasm` (own manifest outside the workspace like the other bindings), a JavaScript module made with `wasm-bindgen` over the `Session` and `Director` operations the Godot and C bindings offer, seeds as `BigInt`, at most 20 qubits; the Godot dungeon exported for the web (`bindings/godot-web` and `tools/export_dungeon_web.py`), attached to the release as an archive; a CI job and a guide page; threads and SIMD in WebAssembly, the circuit puzzle, OpenQASM input, `run` / `Counts`, noise beyond the director's decoherence and the other engines, an npm package, GitHub Pages (a later decision), Unity and any change to the IR, the backends, the director or the existing bindings stay out | On one committed script, decisions, measurements and director logs equal the native build's and amplitudes agree within 1e-12; director logs replay in both directions; refused calls return their code and leave the object as it was; the same seed and inputs give the same run file in the browser as on the desktop and a tampered one is refused at its line; the page plays in Chromium and Firefox, and the owner and one new player have played it; `crates/` is unchanged and no new external dependency enters the workspace | In progress — design #504 (PR #505, `docs/webassembly.md`), slices #506/#507 (binding), #508/#509 (web export), #510/#511 (release archive, guide page), #524 (release); a play-test by a new player is open |
| M33 | A `Session` for games in the Godot binding: gates with an angle and inverse gates, odds set directly, save and restore (`Session::save` / `Session::restore` in `qcore-rt`), a director continued from its log, states that fade (a density-matrix session and `fade`), the correlation of two qubits, a fork for previews, a Windows build checked in CI and a release archive with ready libraries; the same surface in the C, WebAssembly and Python bindings, the MPS and stabilizer engines in Godot, per-gate noise models, macOS, consoles and Steam itself stay out | Odds set by weights are exact within 1e-12; a restored session continues bit for bit like the original on one build, and a damaged save is refused; faded odds equal the measured frequencies within their standard errors and a fade takes no draw; the extension passes both headless checks on Windows, with the outcomes and director logs of Linux and amplitudes within 1e-12, and loads a save written on Linux; counts per seed of existing circuits, the puzzle and the dungeon are unchanged and no new external dependency enters the workspace | Done — design #512 (PR #513, `docs/game-session.md`), slices #514/#515 (gates, odds, correlation, fork), #516/#517 (save and restore), #518/#519 (mixed sessions, fade), #520/#521 (Windows, release archive), #522/#523 (guide page, `odds`), #524 (release) |

M0–M7 and the additions after them are released as v0.1.0 (#55); M8 and the
additions after v0.1.0 as v0.2.0 (#88); M9 and the additions after v0.2.0 as
v0.3.0 (#95); the additions after v0.3.0 as v0.4.0 (#103); the additions after
v0.4.0 as v0.5.0 (#111); the additions after v0.5.0 as v0.6.0 (#123); M10 and the
additions after v0.6.0 as v0.7.0 (#143); M11 as v0.8.0 (#157); M12 as v0.9.0 (#175);
M13 as v0.10.0 (#191); M14 as v0.11.0 (#203); M15 as v0.12.0 (#223); M16 as
v0.13.0 (#239); M17 as v0.14.0 (#257); M18 to M21 and M23 as v0.15.0 (#309); M22 as v0.16.0 (#362); M24 as v0.17.0 (#380); M25 and M26 as v0.18.0 (#423); M27 as v0.19.0 (#443); M28 as v0.20.0 (#457); M29 and M31 as v0.21.0 (#484); M30 as v0.22.0 (#502); M32 and M33 as v0.23.0 (#524); the follow-ups of M33 (#528 to #542) as v0.24.0 (#544); the session panel (#546), Pauli propagation (#549) and the Android build (#552) as v0.25.0 (#548).
`CHANGELOG.md` lists them.

M8 design (#74, `docs/benchmarks/density-matrix-model.md`), implemented in #78:

- **Purpose.** Exact noisy probabilities and expectations without sampling error,
  as the reference the trajectory paths (state vector, MPS) are checked against.
  It does not replace them: memory is 16 · 4^n bytes, 256 MiB at 12 qubits (the
  default limit) and 4 GiB at 14 (the hard limit, explicit opt-in only).
- **Layout.** ρ is a 2n-qubit vector, row index in the high n bits (so the vector
  is ρ in row-major order), driven by the state vector's kernel queue: fusion,
  SIMD, blocking, remapping and the determinism rules carry over. One-qubit gates
  are one `U ⊗ U*` pass on `(q, q+n)`; two-qubit gates a row pass plus a
  conjugate column pass with the existing kernels. Measured against a 16×16
  one-pass kernel for two-qubit gates, which was 1.8–4.0× slower on unitary gates.
- **Noise.** Each error from `NoiseModel::kraus_for` becomes its superoperator
  `Σ K ⊗ K*`: 4×4 folded into the one-qubit gate's pass, 16×16 through one new
  kernel that skips zeros (Pauli channels: 64 of 256 entries). Readout errors
  apply to the sampled bits. No draws for gate errors.
- **Measurement and reset.** Reset is a channel (no draw), as in Aer. Terminal
  measurements sample `Re diag(ρ)` once per run with the state vector's sampler.
  Non-terminal measurements sample and project per shot after a shared prefix;
  since #100 shots share per-outcome branches through the outcome tree of decision
  5, within its memory budget, with the same bits per seed.
  `Session::measure` samples and projects, `Session::reset` is the channel.
- **As built (#78).** Diagonal and X-shaped one-qubit gates run as a row pass and
  a column pass (the cheap scale and swap kernels) instead of a dense 4×4 pass.
  Shots share every op before the first measurement. `Session::density_matrix`
  also returns |ψ⟩⟨ψ| on state-vector and MPS sessions (≤ 14 qubits).
  `fixtures/aer/m8_density_matrix.json` (the M5 noise circuits, the noise-rule
  circuits and one with mid-circuit resets) checks ρ, readout probabilities and
  Pauli expectations against Aer within 1e-10; `tests/density_matrix.rs` checks
  noiseless runs against |ψ⟩⟨ψ| within 1e-12, noisy runs against a dense
  `Σ K ρ K†` reference, Hermiticity, trace, sampling and bitwise independence
  from the execution options.
- **Interfaces.** `DensityMatrix` and `DensityMatrixBackend` in `qcore-sim`,
  `run_on` and `Session::with_density_matrix` in `qcore-rt`; Python
  `method="density_matrix"` for `run`, `estimate` and `Session`, plus
  `density_matrix(circuit, noise=None)` returning a `(2**n, 2**n)` `complex128`
  array.
  `Session::amplitudes` on ρ is an error (a mixed state has no amplitude vector),
  and `expectation(..., noise=...)` is not routed to it: the density matrix is
  always chosen explicitly. `method="auto"` never picks it: it is the reference
  backend, its memory is 4^n, and including it would change the counts `auto`
  gives per seed.

M9 (design #84, implementation #86, `docs/noise-parity.md`): errors on the
same gate compose as in Aer (a qubit-specific chain replaces the all-qubit chain;
adjacent Pauli channels fold into one, so Pauli-only models keep one draw per
gate); rules may name `measure` (before) and `reset` (after); readout errors may
be set per qubit (correlated readout stays out: Aer 0.17.2 never applies it to
one-qubit measurements); `mcp` on three or more qubits is named `mcphase` and
takes Pauli channels of up to 8 qubits (more is a `NoiseError`); ideal rules are
ignored, ideal slots kept. Counts per seed change only for models where an op
matched several errors, Python models that call an `add_*` twice without
`gates`, and models with ideal rules. `fixtures/aer/m9_noise_parity.json` replays
each spec on Aer call by call; every backend matches it within 5σ and the density
matrix within 1e-10 where the reference is Aer's own density matrix.

Pack coupling (#307): `decide_pack` couples followers to the leader by copying,
not by rotating. M19 applied a controlled `Ry(strength · π)` per intent bit, which at
strength 1 makes a follower's bit its own bit XOR the leader's. Agreement therefore
peaked and then fell: three members that see the player (disposition
`[0.55, 0.25, 0.05, 0.15]`, `PlayerNear` 0.9) agreed at most 0.57 (strength 0.37),
and 0.21 at strength 0.8, below independent members (0.30). Given the leader's
intent `l`, each follower now draws from `(1 − s)·P_j + s·[f = l]`, where `P_j` is its own
`intent_distribution`. The follower is prepared by a leader-controlled two-qubit
preparation (uniformly controlled `Ry` and `CX`, no extra qubits). Agreement rises
monotonically to 1, and members with the same disposition and events keep their own
mix. Decisions per seed change for every strength above 0, so replay logs written
with an earlier build stop matching at their first `pack` line. Strength 0 keeps the
M19 circuit op for op, and a 1-member pack still equals `decide_intent`, so both keep
their decisions per seed. `qcore-director` has not been released yet (it is under
`[Unreleased]` in `CHANGELOG.md`), so no released log is affected. A 4-member pack
above strength 0 costs about twice as much (`docs/director.md`, D7).

Known follow-ups:

- After M23 (`docs/variational-extensions.md`, "Out of scope" and "Delivery record"): an
  optimizer that consumes the metric (quantum natural gradient) or the Hessian (Newton)
  belongs to the optimizer track; Hessians and metrics on MPS (an adjoint there needs
  its own design) or through measurements and control flow, a shot-based or mixed-state
  metric, and Bayesian phase estimation stay out.

- After M21 (`docs/classical-extensions.md`, "Out of scope" and "Delivery record"): the
  `for` loop variable in expressions, qubit indices and `pow`, and `float` variables in
  gate angles (Qiskit cannot express either). Qiskit 2.6.2 exports a negative-step `range` with a wrong end
  (`range(4, 0, -2)` as `[4:-2:-1]`). Qiskit 2.6.3 fixes it, so nothing is left to
  report; the pinned version picks the fix up at the next Qiskit bump.

- After M20 (`docs/dungeon.md`, D8): the copying pack coupling (#307, PR #308) replaced the rotating one; M26 retuned the pack strength (0.7) and the Brute (5 HP, 2 damage) under it (`docs/game-noise.md`). The dungeon was played by the owner on Linux only. The `godot` CI job runs its headless check (#490).
- After M19 (`docs/director.md`): the event angle table and `LOOT_ANGLE` were kept after M20's play (magnitudes in the game sufficed); the CI job for the Godot binding and the headless checks landed in #490; the M18 puzzle window is still unplayed by a human (M26's play-test skipped it); the macOS and Windows paths of `qcore.gdextension` remain untested; an optional compact binary replay log stays deferred.
- After M18 (`docs/godot-puzzle.md`): a person has not yet played the puzzle window, so the layout, the bar chart and the mouse flow are unchecked (the headless check covers the rules, the extension and the scene's handlers only); only Linux was built and loaded, the macOS and Windows entries of `qcore.gdextension` are untested; the `godot` CI job builds the binding and runs the headless check (#490); a Unity or C ABI binding and WebAssembly stay out. Noise mechanics and more levels landed in M26.
- Beyond M15 and M16 (`docs/classical-variables.md` and `docs/session-state.md`, "Out
  of scope"; floats, unary minus, `Index` and the loop variable in angles landed in
  M21): angle and signed `int` variables, bit slicing, `input` / `output` variables
  beyond the angle parameters, measurement directly into a variable, variables scoped
  to a block, `Session::measure` / `reset` writing into a session's shared register,
  and a split session run taking the whole circuit's draws in the same order under
  noise.
- Beyond M13 (`docs/variational.md`, "Out of scope"): natural gradients and Hessians, gradients through measurements or
  control flow and on the MPS or stabilizer backends, noise-specific gradient methods,
  Suzuki orders above 2, a global phase in the IR, chemistry Hamiltonians, and
  iterative or Bayesian phase estimation.
- After M22 (`docs/optimizer-extensions.md`, "Out of scope" and "Delivery record"):
  population optimizers other than CMA-ES (COBYLA and constraints came in M29, pinned to
  SciPy 1.15.3, and CMA-ES in M30), adaptive shot schedules and automatic choice of the
  gradient method (they need a cost that takes a shot budget) stay out. `strong_wolfe_search` stays a `#[doc(hidden)]`
  hook for the SciPy fixture tests, not stable API (owner's decision, #364).
- After M24 (`docs/natural-gradient-newton.md`, "Out of scope" and "Delivery record"):
  shot-based metrics and QN-SPSA, metrics and Hessians on MPS or through measurements
  and control flow, metric-aware Adam, metric approximations, bounds for QNG and Newton
  (a projected preconditioned step need not descend; Bertsekas' projected Newton would
  be its own method), and a cost signature that tells the cost which parts a
  line-search trial needs (#368) stay out.
- After M25 (`docs/newton-cg-lbfgsb.md`, "Out of scope" and "Delivery record"):
  trust-exact and trust-krylov, and bounds for Newton-CG and trust-ncg, stay out; the
  cost signature that receives a request, QN-SPSA and adaptive shot schedules came in
  M27, COBYLA and constraints in M29 and CMA-ES in M30 (#383). The fixtures compare SciPy's iterates within `1e-12`
  (`1e-10` for L-BFGS-B), not bitwise, and long Rosenbrock runs only in part. `dcsrch`
  stays a `#[doc(hidden)]` hook for the fixture tests, as `strong_wolfe_search` does.
- After M27 (`docs/shot-aware-optimization.md`, "Out of scope" and "Delivery record"):
  automatic choice of the gradient method (on the request; shot-based and
  block-diagonal metrics came in M28, COBYLA and constraints in M29, CMA-ES in M30),
  other population optimizers, shot-adaptive variants of other
  optimizers, `shot_budget` beyond `Icans`, iCANS2, QN-SPSA's blocking, Hessian delay
  and calibration, and requests on MPS or through measurements and control flow stay
  out. No installed library pins QN-SPSA, iCANS or Rosalin: each is pinned by its
  formulas on replayed random inputs and by statistical tests. `shot_cost` refuses a
  Hessian request (`EstimateError::UnsupportedRequest`; M28 made it answer a metric
  request).

- After M28 (`docs/shot-based-metrics.md`, "Delivery record"):
  automatic choice of the gradient method (COBYLA and constraints came in M29, CMA-ES in M30),
  metrics on MPS or through measurements and control flow, and shot-adaptive variants of
  other optimizers stay out; `shot_budget` for `Qng` is a prediction from reported shots
  (owner decision 5), exact only without backtracking.
- After M29 (`docs/cobyla-constraints.md`, "Out of scope" and "Delivery record"):
  population optimizers (CMA-ES came in M30), constrained gradient methods, constraints on any
  optimizer but `Cobyla`, constraint functions that evaluate circuits or report shots,
  COBYQA and BOBYQA stay out. The pin is to SciPy 1.15.3: 1.16 replaced the Fortran and
  takes other iterates, so `cobyla.json` stays as generated when the fixture environment
  moves on. `Cobyla` evaluates the cost outside `bounds` (owner decision 4). No known
  input ends a run through the inverse check alone; only a unit test covers it.
- After M30 (`docs/cma-es.md`, "Out of scope" and "Delivery record"): other population
  methods, restarts with a growing population (the guide shows a loop), noise handling that
  re-evaluates points or adapts the shots, a shot budget, parallel evaluation of a
  population, the diagonal and limited-memory variants, general constraints and mixed-integer
  parameters stay out. The reference and the Rust code have one author; `purecma` checks the
  update of the state, but not the three formulas where it differs from the tutorial, the
  penalty, the termination or the draws. On a noisy cost the tolerances do not tell when
  noise hides all progress, so `max_evaluations` has to be set. `ln` and `exp` come from the
  platform's mathematics library: equal bits hold for one build on one platform.
- After M26 (`docs/game-noise.md`, "What this is not" and "Delivery record"): no person
  has played the puzzle window, so whether the campaign and the Noise chapter read to a
  player is unchecked (the owner skipped it in the play-test as a game nobody would
  play); the storm's decoherence 0.4 is the design's starting value, not judged on its
  own in play; the owner did not notice the potion key, a candidate for a later UI pass.
  Only depolarizing noise per gate enters the puzzle (no idle or readout errors) and no
  rotation gates. A C ABI or Unity binding is the next game-track milestone;
  WebAssembly (now M32), a compact binary replay log, a separate
  RNG and replay library and Wave Function Collapse generators stay out.
- After M33 (`docs/game-session.md`): the prototypes still compared amplitudes by hand for the
  phase between two ways, so `QCoreSession` gained `wave` and `link` (#528, last section of the
  record). The C and WebAssembly bindings offer the same surface since #530, through one copy of the
  logic in `qcore_director::register`, and the Python `Session` since #536 (without the director). Turns under a condition
  (`rotate_if`, #540) and the entanglement of a pair or of one qubit with the rest
  (`entanglement`, #542) came to all four bindings at once. The Godot addon shows a session
  while a game runs (`QCoreSessionPanel`, #546). A general Pauli expectation in
  the game bindings stays out.
- After M17 (`docs/algorithms.md`, "After D3"): order finding with one control qubit came in
  #532, in Python in #538; Beauregard's adders, which would make Shor's gate count polynomial,
  stay out.
- Density matrix: with fusion on, noisy gates fold into superoperator passes (#139,
  decision 6, `docs/benchmarks/density-matrix-fold.md`), after the batched 16×16
  error kernel (#93, `docs/benchmarks/density-matrix-noise.md`). Noisy runs now cost
  1.0–1.7× a noiseless one on all cores (1.2–3.0× before), random-d20 about 1.0× from
  10 qubits. What remains is the 16×16 pass of every noisy two-qubit gate, which
  dominates the noisy QFT (1.2–1.7×; folding gains only a few percent there at 12
  qubits). Product two-qubit channels as two 4×4 passes were measured as a loss and
  dropped (#93).

- Automatic backend choice (#69) uses thresholds measured on one CPU and the
  benchmark families. Under gate noise a cap that first binds after the first shot
  now keeps the MPS shots and grows by half (#127); under mid-circuit measurement without
  gate noise a late bind still discards them. Keeping them and running the other shots
  on the state vector was measured and not adopted (#137, last section of
  `docs/benchmarks/auto-backend.md`): it saves only the state-vector time of the kept
  shots (0.80× at 13 of 64 shots where the state vector pays per shot, 0.98–1.00× where
  its outcome tree shares the work), and its counts would equal an explicit state-vector
  run only up to rounding at a draw.
- After #71 (`docs/benchmarks/mps-jacobi.md`) no single SVD stage dominates. A
  second QR before Jacobi (Drmač's "QR twice") was measured as a loss and dropped
  (#140): the pivoted QR already leaves 3.2–4.6 sweeps per SVD, the second QR saves
  0.2–0.5 of them and costs about one, so MPS runs were 4–14 % slower at χ ≥ 4. The
  operator path for non-diagonal distant gates (`cx` has operator Schmidt rank 2)
  stays unmeasured, since the diagonal case suggests it would gain little. The
  automatic backend choice's MPS thresholds were re-measured after #71 (#83, last section of
  `docs/benchmarks/auto-backend.md`): MPS is faster by up to 3× and the break-even χ
  rose 1.4–1.8×, but the rule is unchanged (a higher cap would let QFT run to the end
  at 11× the state-vector time).

On the stabilizer backend, a `run_shots` with terminal measurements still costs one
O(n³) symbolic measure-all before the first shot (#72); stabilizer sessions refuse every op that is not Clifford,
and their `probabilities` and `statevector` stop at 30 qubits like the other engines'; circuits with mid-circuit measurement or reset share work in an outcome
tree (#100) except under gate-error trajectories (idle relaxation on `delay`
included) and on MPS, and a measurement whose outcome is random still costs a
probability and a projection pass the first time each branch reaches it, so a
terminal `measure_all` after a mid-circuit measurement grows the tree by one node
per measurement and shot (sampling such a tail at once would change the draws per
seed); noise inserts no idle errors by itself (only on explicit `delay` ops, as
Aer; gate durations and scheduling are not modelled), has no Kraus channels on
three or more qubits and no correlated readout errors (M9 record, D6); the
shot-based estimator measures qubit-wise commuting groups only (general commuting
groups measured and declined, decision 8, #125) and keeps the equal split per group
as its default; the Python
module returns NumPy arrays for amplitudes, probabilities and samples and ships
type stubs (`bindings/python/python/qcore/__init__.pyi`, checked against the runtime API by name,
signature and docstring, #106; the docstrings are generated from `src/lib.rs`, #135); the QASM
subset takes only affine parameter expressions (#73), `pow(k) @` only for a
constant integer k and `delay` only with a literal duration (no `duration` or
`stretch` values, #98), and lowers controlled gates to phases and
one-qubit gates, so `to_qasm3` and noise models see the lowered ops (#91); Qiskit
2.6 mis-exports an `mcphase` whose angle is a parameter expression (decision 10); fusion stops at two-qubit blocks on purpose — a cost model showed
three-qubit blocks trade 20–35 % fewer passes for 30–120 % more arithmetic, a gain
only for memory-bound runs and a loss elsewhere
(`docs/benchmarks/three-qubit-fusion-model.md`); cache blocking only covers
kernels on qubits below the chunk size; qubit remapping with batched permutation
passes extends it (−32 to −55 % against blocking alone at 22–26 qubits on all cores,
`docs/benchmarks/batched-permutation.md`). It reached the gain modelled for a fully
parallel `unsafe` pass, so `unsafe` stays limited to the AVX2 calls, and an
out-of-place gather is rejected for doubling memory
(`docs/benchmarks/batched-permutation-model.md`). The remapping threshold (22
qubits) was re-measured with batched permutations and holds: remapping still loses
on states that fit in L3 and breaks even at 21 qubits. It and the chunk size are
tuned on one CPU. SIMD relies on compiler
vectorisation of the AVX2 build (no hand-written intrinsics, no AVX-512, no FMA by
design); timings in `docs/benchmarks/`.

## Non-goals (for now)

- Real hardware access.
- Claims of performance or quantum advantage.
