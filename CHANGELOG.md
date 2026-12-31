# Changelog

All notable changes to Q-Core are recorded here. Versions follow
[Semantic Versioning](https://semver.org/); before 1.0 a minor version may change
the public API. Each item links its issue and pull request; the design decisions
behind them are in [docs/DESIGN.md](docs/DESIGN.md).

## [Unreleased]

## [0.25.0] — 2027-01-01

A panel that shows a game session while the game runs, games on Android phones, and expectation
values on far more qubits. `QCoreSessionPanel`, a script in the Godot addon, lists each qubit's
odds of 1, its wave and how tied it is to the rest, and every pair's entanglement and
correlation, in a corner of the screen; it only reads, so a game plays the same with it or
without it. `QCoreSession.is_mixed()` tells a density-matrix session apart. Pauli propagation
computes expectation values on up to 10 000 qubits for shallow or near-Clifford circuits, in
Rust and Python, with a guaranteed error bound on each value. The Godot addon now carries
Android libraries beside the Linux and Windows ones, so a game exports to a phone; it has passed
automated checks in an emulator but has not yet been played on a real phone. Counts per seed of
existing circuits and the save format are unchanged. The prebuilt wheels, the sdist and the
Godot addon are attached to the GitHub release; nothing is published to crates.io, PyPI or npm.

A director's replay log is checked only by the version that wrote it: logs of 0.24.0 are
refused, as with every new version.

### Added

- `QCoreSessionPanel` in the Godot addon shows a session while the game runs: each qubit's odds,
  wave and tie to the rest, and the entanglement and correlation of every pair. It only reads,
  keeps to a corner of the screen (`corner`), has a smaller `compact` size, and F3 shows and
  hides it. `QCoreSession.is_mixed()` and `Session::is_mixed` in `qcore-rt`
  tell a density-matrix session apart ([#546](https://github.com/itopall/Q-Core/issues/546))
- Pauli propagation computes expectation values on up to 10 000 qubits, for shallow, near-Clifford
  or weakly rotating circuits on any layout: `qcore.pauli_propagation` in Python,
  `qcore_rt::pauli_propagation` in Rust. It drops small Pauli strings to stay fast, so values can
  be approximate; each comes with a guaranteed `error_bound`, and `bound_is_informative` is false
  when the error is not known ([#549](https://github.com/itopall/Q-Core/issues/549))
- The Godot addon carries libraries for Android, arm64 for phones and x86-64 for emulators, and
  an Android export takes the right one along; `tools/build_godot_android.py` builds them with
  the Android NDK. Android 7 (API 24) and newer, no 32-bit build. The binding's tests pass on
  both, and a game starts in an Android emulator with the OpenGL renderer; no real phone and no
  Vulkan yet ([#552](https://github.com/itopall/Q-Core/issues/552))

## [0.24.0] — 2026-12-31

What the game prototypes asked for after M33, in every binding. A game session in Godot,
C, JavaScript and Python now reads how two ways of a qubit stand to each other (`wave`), links
a fresh qubit by a chosen share (`link`), turns a qubit only where chosen qubits are 1
(`rotate_if`) and measures how entangled two qubits are, or one with the rest
(`entanglement`). The C and WebAssembly bindings and Python get the whole session surface of
M33, and one copy of its logic lives in `qcore_director::register`; a save loads in every
binding. Shor's order finding needs only `⌈log₂ n⌉ + 1` qubits with one control qubit, in Rust
and Python. Counts per seed of existing circuits and the save format are unchanged. The
prebuilt wheels, the sdist and the Godot addon are attached to the GitHub release; nothing is
published to crates.io, PyPI or npm. The browser dungeon archive is not part of this
release, since it was not play-tested in a browser; `qcore-dungeon-web-0.23.0.zip` still
works with its own build.

A director's replay log is checked only by the version that wrote it: logs of 0.23.0 are
refused, as with every new version.

### Added

- `QCoreSession.wave` in the Godot binding reads how two ways of a qubit, or of a linked group,
  stand to each other: how strongly they interfere and whether they will add up or cancel.
  `QCoreSession.link` links a fresh qubit to another one so that both agree in a chosen share of
  cases, without destroying more of the first one's interference than that share needs. The guide
  shows both on a second example (`docs/guide/godot-games.md`)
  ([#528](https://github.com/itopall/Q-Core/issues/528))
- The C and WebAssembly bindings do with a session what the Godot binding does: the gates `Y`, `SDG`,
  `TDG` and `SWAP`, rotations, odds set and read directly, links, waves, correlation, copies to look
  ahead with, saves, mixed sessions that fade, and a director continued from its log. A save loads in
  all three bindings. New status code `QCORE_SAVE_FORMAT`; `QCORE_ABI_VERSION` is unchanged.
  `qcore_director::register` holds the shared logic, and `Session::save_len` in `qcore-rt` gives the
  size of a save without running the queued gates
  ([#530](https://github.com/itopall/Q-Core/issues/530))
- `qcore.Session` in Python does the same: `prepare`, `odds`, `correlation`, `wave`, `link`,
  `fade`, `fork`, `save` and `Session.restore`, with a section and an example in the sessions
  guide. A save from Python loads in the other bindings and back
  ([#536](https://github.com/itopall/Q-Core/issues/536))
- `qcore_algo::iterative_order_finding`: order finding with one control qubit, measured and
  reset after each bit, so Shor's circuit needs `⌈log₂ n⌉ + 1` qubits: 7 for 35 and 9 for
  143, where `order_finding` needs 18 and 24. `order_from_bits` decodes its register
  ([#532](https://github.com/itopall/Q-Core/issues/532)); in Python as
  `qcore.iterative_order_finding` ([#538](https://github.com/itopall/Q-Core/issues/538))
- Turns under a condition in every game binding: `rotate_if` in Godot, `qcore_session_rotate_if` in
  C, `rotateIf` in JavaScript and `Session.rotate_if` in Python turn a qubit with `RX`, `RY`, `RZ`
  or `P` only where every chosen control qubit is 1, exact for any number of controls, over
  `qcore_director::register::rotate_if` ([#540](https://github.com/itopall/Q-Core/issues/540))
- How entangled qubits are, in every game binding: `entanglement(a, b)` gives 0 to 1 for two
  qubits in any basis and on mixed sessions too (the concurrence of their two-qubit state), and
  `entanglement_with_rest(qubit)` how tied one qubit is to all the others; C
  `qcore_session_entanglement` and `_with_rest`, JavaScript `entanglement` and
  `entanglementWithRest`, over `qcore_director::register` ([#542](https://github.com/itopall/Q-Core/issues/542))

### Changed

- `qcore-godot-<version>.zip` holds the guide's Godot pages in `addons/qcore/guide`, and its
  readme points there, since the repository is private. Links to pages outside the archive
  become plain text ([#534](https://github.com/itopall/Q-Core/issues/534))

### Fixed

- The example projects' `qcore.gdextension` files ask for Godot 4.6, as the extension needs
  since 0.23.0, not 4.1 ([#534](https://github.com/itopall/Q-Core/issues/534))

## [0.23.0] — 2026-12-27

Milestone M33 ships: `QCoreSession` in the Godot binding now sets and reads odds directly,
turns by an angle, looks ahead on a copy, saves and restores, and lets states fade. The Godot
extension also runs on Windows, and `qcore-godot-0.23.0.zip` holds ready libraries for Linux
and Windows, so a game needs no Rust (see
[docs/guide/godot-games.md](docs/guide/godot-games.md)). M32 brings Q-Core to the browser: a
JavaScript module (`bindings/wasm`) and the dungeon as a web page,
`qcore-dungeon-web-0.23.0.zip` (see [docs/guide/web.md](docs/guide/web.md)); a play-test by
a new player is still open. Counts per seed of existing circuits are unchanged. The prebuilt
wheels, the sdist and both archives are attached to the GitHub release; nothing is published
to crates.io, PyPI or npm. The C library (`bindings/c`) and the JavaScript module are built
from the tag (see [docs/guide/c.md](docs/guide/c.md) and
[bindings/wasm/README.md](bindings/wasm/README.md)).

**Breaking change** (allowed before 1.0): `SimError` gains `NeedsDensityMatrix`,
`InvalidProbability` and `InvalidState`, so an exhaustive `match` on it needs new arms.

A director's replay log is checked only by the version that wrote it: logs of 0.22.0 are
refused, as with every new version.

### Added

- `QCoreSession` in the Godot binding (M33, `docs/game-session.md`): the gates `Y`, `SDG`, `TDG`
  and `SWAP`, rotations by an angle (`rotate`), odds set directly (`prepare`), the correlation
  of two qubits (`correlation`) and a copy to look ahead with (`fork`). `Session::fork` in
  `qcore-rt` gives the copy a generator of its own ([#514](https://github.com/itopall/Q-Core/issues/514))
- Saving a session (M33, `docs/game-session.md` D3): `Session::save` and `Session::restore` in
  `qcore-rt`, `QCoreSession.save` and `QCoreSession.restore` in the Godot binding. A restored
  session continues bit for bit on one build, and damaged bytes are refused.
  `QCoreDirector.from_log` continues a director from its log ([#516](https://github.com/itopall/Q-Core/issues/516))
- States that fade (M33, `docs/game-session.md` D4): `Session::depolarize` in `qcore-rt` makes
  one qubit of a density-matrix session less certain without a random draw.
  `QCoreSession.create_mixed` and `QCoreSession.fade` in the Godot binding, on at most 10
  qubits ([#518](https://github.com/itopall/Q-Core/issues/518))
- The Godot extension on Windows (M33, `docs/game-session.md` D7): CI builds it, runs its tests
  and both headless checks there, and compares outcomes, director logs and saves with Linux.
  Each release gets `qcore-godot-<version>.zip`, an `addons/qcore` folder with ready libraries
  for Linux and Windows, so a game needs no Rust ([#520](https://github.com/itopall/Q-Core/issues/520))
- `QCoreSession.odds` in the Godot binding reads the exact odds of chosen qubits, in the order
  `prepare` sets them, and a guide page shows how to make a game with sessions
  (`docs/guide/godot-games.md`), with an example that the headless check runs (M33) ([#522](https://github.com/itopall/Q-Core/issues/522))
- `bindings/wasm` (M32, `docs/webassembly.md` D1, D2 and D5): a JavaScript module with
  TypeScript types over `Session` and `Director`, made with `wasm-bindgen`. Seeds are
  `BigInt`s, registers stop at 20 qubits, and refused calls throw an `Error` with a `code`.
  Decisions, measurements and director logs equal the native ones on a test script that CI
  runs in Node ([#506](https://github.com/itopall/Q-Core/issues/506))
- The dungeon in a browser (M32, `docs/webassembly.md` D3): `bindings/godot-web` builds the
  Godot extension for WebAssembly and `tools/export_dungeon_web.py` exports
  `examples/dungeon` as a web page. The same seed and inputs give the same run file as on the
  desktop ([#508](https://github.com/itopall/Q-Core/issues/508))
- The browser dungeon as a release archive, with the command that serves it, a guide for
  players and the licences of everything in it, and a guide page for the browser with a tested
  JavaScript example (M32, `docs/webassembly.md` D6) ([#510](https://github.com/itopall/Q-Core/issues/510))

## [0.22.0] — 2026-12-24

Milestone M30 ships: CMA-ES, a derivative-free optimizer for costs that are noisy or have
no gradient, as `optimize::CmaEs` in Rust and `minimize(..., method="cma_es")` in Python.
It follows an independent reference within `1e-10` over whole runs. The `vqe` examples and
the guide's Optimizers section show it on exact and on shot-based energies. The C ABI and
the Godot extension now have CI jobs. Every existing optimizer gives the same result bit
for bit, and counts per seed of existing circuits are unchanged. Like 0.21.0, it ships as
prebuilt wheels and the sdist attached to the GitHub release; nothing is published to
crates.io or PyPI. The C library (`bindings/c`) and the Godot extension (`bindings/godot`)
are not part of the wheels: build them from the tag (see
[docs/guide/c.md](docs/guide/c.md) and [docs/guide/godot.md](docs/guide/godot.md)).

**Breaking change** (allowed before 1.0): `StopReason` gains `Diverged`, so an exhaustive
`match` on it needs a new arm.

### Added

- `optimize::CmaEs` (M30, `docs/cma-es.md` D1–D5): CMA-ES, a derivative-free optimizer for
  costs that are noisy or have no gradient, with the default parameters of Hansen's
  tutorial, box `bounds` that no evaluation leaves, and `return_mean` for noisy costs. It
  follows an independent reference within `1e-10` over whole runs. `StopReason` gains
  `Diverged`. Breaking: an exhaustive match on `StopReason` needs a new arm. Every existing
  optimizer gives the same result bit for bit
  ([#496](https://github.com/itopall/Q-Core/issues/496)).
- Python: `minimize(..., method="cma_es")` (M30, `docs/cma-es.md` D7, D8) with
  `initial_step`, `population`, `max_evaluations`, `value_tolerance`, `step_tolerance`,
  `seed`, `return_mean` and `bounds`; `jac` defaults to `False`, and `reason` can be
  `"diverged"`. The `vqe` examples in Rust and Python run CMA-ES on exact and shot-based
  energies, `cma_es_restarts.py` restarts it with a doubled population, and the guide says
  when to use it ([#498](https://github.com/itopall/Q-Core/issues/498)).
- Milestone M30 is complete: CMA-ES in Rust and in Python. Known limits: on a noisy cost
  the tolerances do not tell when noise hides all progress, so set `max_evaluations`; there
  is no built-in restart, shot budget or parallel evaluation; bounds are the only
  constraints; with exact gradients L-BFGS needs far fewer evaluations. Equal bits hold for
  one build on one platform. See the delivery record in [docs/cma-es.md](docs/cma-es.md)
  ([#500](https://github.com/itopall/Q-Core/issues/500)).
- CI jobs for the C ABI (with a check that `qcore.h` matches the source) and for the Godot
  extension (with the headless checks of the puzzle and the dungeon in Godot 4.8). Changes
  under `examples/` now start CI
  ([#490](https://github.com/itopall/Q-Core/issues/490)).

### Fixed

- The Godot projects' README steps: Godot 4.8 aborted on the first import of a clean
  checkout, so the extension is listed beforehand
  ([#490](https://github.com/itopall/Q-Core/issues/490)).

## [0.21.0] — 2026-12-23

Milestones M29 and M31 ship. M29 adds COBYLA, the first optimizer here that takes
constraints: `optimize::Cobyla` with `Constraints` in Rust and
`minimize(..., method="cobyla", constraints=[...])` in Python, equal to SciPy 1.15.3 bit
for bit on the fixture's runs. The `vqe` examples and the guide's Optimizers section show
it. M31 adds a C ABI for games: a shared library and a header, `qcore.h`, over the
interactive `Session` and the quantum `Director`, with a C example and a guide page.
Every existing optimizer gives the same result bit for bit, and counts per seed of
existing circuits are unchanged. Like 0.20.0, it ships as prebuilt wheels and the sdist
attached to the GitHub release; nothing is published to crates.io or PyPI. The C library
(`bindings/c`) and the Godot extension (`bindings/godot`) are not part of the wheels:
build them from the tag (see [docs/guide/c.md](docs/guide/c.md) and
[docs/guide/godot.md](docs/guide/godot.md)).

**Breaking changes** (allowed before 1.0): `OptimizeResult` gains `max_violation`, so a
struct literal needs it. `StopReason` gains `RadiusTolerance`, `Infeasible` and
`RoundingErrors`, so an exhaustive `match` on it needs new arms.

### Added

- `optimize::Cobyla` (M29, `docs/cobyla-constraints.md` D1–D4): Powell's derivative-free
  trust-region method on linear approximations, ported from the Fortran of SciPy 1.15.3
  `minimize(method="COBYLA")` and equal to it bit for bit on the fixture's runs, with
  inequality and equality constraints through `Constraints` (`at_least_zero`,
  `equal_zero`) and `bounds`. The cost can be evaluated outside the bounds; a converged
  result never violates a constraint by more than `feasibility_tolerance`.
  `OptimizeResult` gains `max_violation`, and `StopReason` gains `RadiusTolerance`,
  `Infeasible` and `RoundingErrors`. Breaking: a struct literal of `OptimizeResult` and an
  exhaustive match on `StopReason` need updating. Every existing optimizer gives the same
  result bit for bit
  ([#478](https://github.com/itopall/Q-Core/issues/478)).
- Python: `minimize(..., method="cobyla")` (M29, `docs/cobyla-constraints.md` D6, D8) with
  `initial_radius`, `final_radius`, `max_evaluations`, `feasibility_tolerance`, `bounds`
  and `constraints`, a list of SciPy's `{"type": "ineq" | "eq", "fun": f}` dictionaries. An
  exception in a constraint function propagates unchanged, and every other method refuses
  `constraints`. `OptimizeResult` gains `max_violation`, and `reason` can be
  `"radius_tolerance"`, `"infeasible"` or `"rounding_errors"`. The `vqe` examples (Rust and
  Python) and the guide's Optimizers section show a VQE run with bounded entanglement
  ([#480](https://github.com/itopall/Q-Core/issues/480)).
- Milestone M29 is complete: COBYLA with inequality and equality constraints, in Rust and
  in Python. Known limits: it follows SciPy 1.15.3, not the rewritten COBYLA of SciPy 1.16
  and later; it evaluates the cost outside the bounds; no other optimizer takes
  constraints, and constraint functions are classical. CMA-ES and constrained gradient
  methods stay out. See the delivery record in
  [docs/cobyla-constraints.md](docs/cobyla-constraints.md)
  ([#482](https://github.com/itopall/Q-Core/issues/482)).
- `bindings/c` (M31, `docs/c-abi.md`): the C ABI, a shared library `qcore_c` and the
  committed header `include/qcore.h` with the functions of `Session`: apply a gate,
  measure, peek at probabilities and amplitudes. Handles are opaque, every other output
  goes to memory the caller owns, and each call returns a status code with a message per
  thread; a refused call leaves the handle as it was, and a panic does not cross the
  boundary. Results equal the Rust API bit for bit
  ([#470](https://github.com/itopall/Q-Core/issues/470)).
- The `Director` functions and its replay log in the C ABI
  ([#474](https://github.com/itopall/Q-Core/issues/474)).
- Milestone M31 is complete, with the C example `examples/c-director` and the guide page
  [Games through C](docs/guide/c.md). Known limits: only Linux x86-64 is tested, there are
  no prebuilt binaries and no CI job, and the ABI may change between Q-Core versions. See
  [docs/c-abi.md](docs/c-abi.md)
  ([#476](https://github.com/itopall/Q-Core/issues/476)).

## [0.20.0] — 2026-12-23

Milestone M28 ships: quantum natural gradient from shots, in Rust and in Python. The
metric tensor now comes in three parts, the full metric by the parameter-shift rule on
the fidelity, and its block-diagonal and diagonal approximations, each exact
(`metric_tensor_approx`) or estimated from shots (`metric_tensor_shots`); `Request`
carries the part and its shots, `shot_cost` answers a metric request and counts its
shots, and `Qng` gains `absolute_metric` for sampled metrics that turn indefinite and a
`shot_budget`. The `qng_shots` example and the guide's expectation and Rust pages show
it. Default options give every existing optimizer the same result bit for bit, and
counts per seed of existing circuits are unchanged. Like 0.19.0, it ships as prebuilt
wheels and the sdist attached to the GitHub release; nothing is published to crates.io
or PyPI. The Godot extension (`bindings/godot`) is not part of the wheels: build it from
the tag (see [docs/guide/godot.md](docs/guide/godot.md)).

**Breaking changes** (allowed before 1.0): `Qng` gains `metric`, `absolute_metric`,
`value_shots`, `gradient_shots`, `metric_shots` and `shot_budget`, so a struct literal
without `..Default::default()` needs them. `OptimizeError` gains `ShotsRequired`, so an
exhaustive `match` on it needs a new arm. `shot_cost` no longer refuses a metric request
(a Hessian request still fails with `UnsupportedRequest`). `Request` is
`#[non_exhaustive]`, and `SimError`, `IrError` and `EstimateError` gain no variants.

- `Request` gains `metric_approx` and `metric_shots`; `exact_cost`, `shot_cost` and
  `ShotCost` answer metric requests (`shot_cost` from shots, with a second seed
  generator, so existing runs repeat); `Qng` gains `metric`, `absolute_metric`,
  `value_shots`, `gradient_shots`, `metric_shots` and `shot_budget`
  ([#451](https://github.com/itopall/Q-Core/issues/451)). Breaking: a `Qng` struct
  literal without `..Default::default()`, and an exhaustive match on `OptimizeError`
  (new `ShotsRequired`), need updating. A `shot_cost` metric request no longer fails
  with `UnsupportedRequest`; a Hessian request still does.
- Python: `metric_tensor(circuit, values, approx="full" | "block" | "diag", shots=None,
  seed=0)`, `Request(metric_approx=..., metric_shots=...)` and the `qng` options
  `metric`, `absolute_metric`, `value_shots`, `gradient_shots`, `metric_shots` and
  `shot_budget` through `minimize`; the shot options need `pass_request=True`. The
  `qng_shots` example runs QNG over a shot cost in Rust and in Python, and the guide's
  expectation and Rust pages show it
  ([#453](https://github.com/itopall/Q-Core/issues/453)).
- Milestone M28 is complete: quantum natural gradient runs from shots, with the full
  metric by the fidelity shift rule or its block-diagonal and diagonal approximations,
  metric shots in the shot accounting and `absolute_metric` for sampled metrics that
  turn indefinite. Known limits: `Qng`'s `shot_budget` is a prediction from reported
  shots (exact only without backtracking); metrics on MPS or through measurements and
  control flow, automatic choice of the gradient method, COBYLA, general constraints and
  CMA-ES stay out. See the delivery record in
  [docs/shot-based-metrics.md](docs/shot-based-metrics.md)
  ([#455](https://github.com/itopall/Q-Core/issues/455)).

## [0.19.0] — 2026-12-21

Milestone M27 ships: shot-aware optimization in Rust and in Python. Every optimizer now
tells the cost what each evaluation needs through `Request`, costs report the shots they
ran and their standard errors, and three shot-frugal methods arrive — iCANS, Rosalin
(`Icans` over weighted term sampling) and QN-SPSA — along with `exact_cost`,
`shot_cost`, `fidelity` and `fidelity_shots`; the guide's expectation and Rust pages
show them. Through `minimize`, every existing optimizer gives the same result bit for
bit, and counts per seed of existing circuits are unchanged. Like 0.18.0, it ships as
prebuilt wheels and the sdist attached to the GitHub release; nothing is published to
crates.io or PyPI. The Godot extension (`bindings/godot`) is not part of the wheels:
build it from the tag (see [docs/guide/godot.md](docs/guide/godot.md)).

Milestone M27, shot-aware optimization, designed in
[docs/shot-aware-optimization.md](docs/shot-aware-optimization.md)
([#429](https://github.com/itopall/Q-Core/issues/429),
[#430](https://github.com/itopall/Q-Core/pull/430)) and closed out in
[#441](https://github.com/itopall/Q-Core/issues/441): every optimizer now tells the cost
what each evaluation needs (parts and shots), costs report the shots they ran and their
standard errors, and three shot-frugal methods arrive — iCANS, Rosalin (iCANS over
weighted term sampling) and QN-SPSA — in Rust and in Python. Through `minimize` every
existing optimizer gives the same result bit for bit, and counts per seed of existing
circuits are unchanged.

### Added

- Cost requests (M27 slice 1, `docs/shot-aware-optimization.md` D1–D3): every optimizer
  now tells the cost what each evaluation needs through `Optimizer::minimize_requested`
  and a `Request` (gradient, metric, Hessian, shots for the value and per gradient
  component). Line-search and trust-region trials ask for the value only (value and
  gradient for the Wolfe searches); an accepted trial that lacks a part gets one
  follow-up call for just that part, so a request-aware cost computes Hessians and
  metrics only at iterates. `minimize` keeps its signature as a wrapper whose cost
  ignores the request: such a cost returns every part, no follow-up call happens, and
  every optimizer gives the same result bit for bit.
  `NelderMead::minimize_with_simplex_requested` is the twin of `minimize_with_simplex`,
  and `RequestedCost` names the request-taking cost type.
  `Evaluation` gains `shots`, `value_std_error` and `gradient_std_errors` (with
  `with_shots` and `with_std_errors`); `Step` and `OptimizeResult` gain `shots`, the
  running sum of reported shots, or `None` once a call reported none
  ([#431](https://github.com/itopall/Q-Core/issues/431)).
- Shot-aware building blocks (M27 slice 2, `docs/shot-aware-optimization.md` D4):
  `Allocation::Sampled`, Rosalin's weighted random sampling of terms (each shot
  measures one term drawn by `|c_k| / Σ|c_k|`; unbiased, with per-shot variance
  `M² − (⟨O⟩ − c_I)²`); `parameter_shift_per_component`, the parameter-shift gradient
  with shots per parameter (equal shots give `parameter_shift` bit for bit);
  `fidelity`, `|⟨ψ(x)|ψ(y)⟩|²` from two state vectors, and `fidelity_shots`, its
  compute–uncompute estimate `U(y)† U(x)` (no IR change: the inverse is built inside
  `qcore_rt`); and two costs taking a `Request`: `exact_cost`, which computes only the
  requested parts, and `shot_cost`, which estimates the value and gradient with the
  requested shots and reports shots and standard errors
  ([#433](https://github.com/itopall/Q-Core/issues/433)).
- `optimize::Icans` (M27 slice 3, `docs/shot-aware-optimization.md` D6): iCANS, gradient
  descent that sets each parameter's gradient shots per iteration from bias-corrected
  running averages of the gradient and its per-shot variance, capped at the shots of
  the parameter with the largest expected gain per shot. It needs the gradient's
  standard errors (`StdErrorRequired`) and a Lipschitz constant, and can stop on a
  `shot_budget` of requested shots (`StopReason::ShotBudget`). Over `shot_cost` with
  `Allocation::Sampled` it is Rosalin
  ([#435](https://github.com/itopall/Q-Core/issues/435)).
- `QnSpsa` (M27 slice 4, `docs/shot-aware-optimization.md` D5): quantum-natural SPSA,
  SPSA's gradient estimate preconditioned by a running average of a
  simultaneous-perturbation metric estimate from four fidelities per resampling,
  regularised as `|Ḡ| + βI` (`regularization`, default `1e-2`) through a crate-private
  cyclic Jacobi eigensolver. It takes `Spsa`'s gains and options (no calibration) and
  the fidelity through `QnSpsa::minimize_with_fidelity` (or
  `minimize_with_fidelity_requested`), which `qcore_rt::fidelity` and a closure over
  `fidelity_shots` both fit; `Optimizer::minimize` on it fails with
  `OptimizeError::FidelityRequired` before any evaluation
  ([#436](https://github.com/itopall/Q-Core/issues/436)).
- Python, shot-aware optimization (M27 slice 5, `docs/shot-aware-optimization.md` D8):
  `qcore.minimize(..., pass_request=True)` calls `fun(x, request)` with a `qcore.Request`,
  and any `fun` may return a `qcore.Evaluation` (shots, standard errors); `method="icans"`
  and `method="qnspsa"` (with `fidelity=`); `qcore.exact_cost`, `qcore.shot_cost`
  (`allocation="sampled"` for Rosalin, also accepted by `estimate` and
  `parameter_shift`) and `qcore.fidelity`; `OptimizeResult.shots` and
  `history_shots`. In Rust, `qcore_rt::ShotCost`, the owned form of `shot_cost`. New
  examples `shot_aware.rs` and `shot_aware.py`, shown in the guide's expectation and Rust
  pages ([#439](https://github.com/itopall/Q-Core/issues/439)).

### Changed

- Breaking: `Optimizer`'s required method is now `minimize_requested`, and `minimize` is
  provided. A type outside Q-Core that implements `Optimizer` renames its `minimize`
  and takes the extra `&Request` argument. `Evaluation`, `Step` and `OptimizeResult`
  gain public fields (struct literals need them), and `OptimizeError`
  (`StdErrorRequired`, `FidelityRequired`) and `StopReason` (`ShotBudget`) gain
  variants that exhaustive matches must cover; the Python module reports
  `"shot_budget"` as a reason
  ([#431](https://github.com/itopall/Q-Core/issues/431)).
- Breaking: `Allocation` gains `Sampled` and `EstimateError` gains `UnsupportedRequest`,
  which exhaustive matches must cover
  ([#433](https://github.com/itopall/Q-Core/issues/433)).

### Known limitations

- M27: no installed library pins QN-SPSA, iCANS or Rosalin; each is checked against its
  paper's formulas on replayed random inputs and by statistical tests, not against a
  reference implementation. `shot_cost` gives values and gradients only (a metric or
  Hessian request is `EstimateError::UnsupportedRequest`), so QNG and Newton have no
  shot-based run yet. `shot_budget` exists only on `Icans`; iCANS2 and QN-SPSA's
  blocking, Hessian delay and calibration are left out.
- M27: iCANS at its default `min_shots = 2` can, from a noisy variance estimate, ask for
  one iteration larger than the remaining budget and stop early; the examples use
  `min_shots = 10`.

**Breaking changes** (allowed before 1.0): `Optimizer`'s required method is now
`minimize_requested`, with `minimize` provided (an external `Optimizer` implementation
renames its `minimize` and takes `&Request`). `Evaluation` gains `shots`,
`value_std_error` and `gradient_std_errors`, and `Step` and `OptimizeResult` gain
`shots`, so struct literals of them need the new fields. `OptimizeError` gains
`StdErrorRequired` and `FidelityRequired`, `StopReason` gains `ShotBudget`, `Allocation`
gains `Sampled`, and `EstimateError` gains `UnsupportedRequest`, so exhaustive `match`es
on them need new arms (the Python module reports `"shot_budget"` as a stop reason).
`SimError` and `IrError` gain no variants, and no other crate's public enums or structs
change.

## [0.18.0] — 2026-12-20

Milestones M25 and M26 ship. M25 adds Newton-CG, trust-region Newton-CG and L-BFGS-B
behind the unchanged `Optimizer` trait, in Rust and in Python, each matching SciPy 1.15.3
point for point. M26 brings noise into the games: the circuit puzzle gets a twelve-level
campaign whose noisy levels are judged on the density matrix, the director gets
decoherence on its intent decisions, and the dungeon moves to rules 3; the guide's Godot,
director and dungeon pages describe them, and no person has played the puzzle window
yet (see Known limitations). Every existing
optimizer gives the same result bit for bit, counts per seed of existing circuits are
unchanged, and the director's decisions per seed are unchanged at the default
decoherence 0. Like 0.17.0, it ships as prebuilt wheels and the sdist attached to the
GitHub release; nothing is published to crates.io or PyPI. The Godot extension
(`bindings/godot`) is not part of the wheels: build it from the tag (see
[docs/guide/godot.md](docs/guide/godot.md)).

Guide section on Trotter circuits (Suzuki orders) and phase estimation, canonical and
iterative, with a Python and a Rust example (`docs/guide/algorithms.md`,
`docs/guide/rust.md`). Documentation only; no code or behaviour changes.

Milestone M25, Newton-CG, trust-region and L-BFGS-B optimizers, designed in
[docs/newton-cg-lbfgsb.md](docs/newton-cg-lbfgsb.md)
([#386](https://github.com/itopall/Q-Core/issues/386),
[#389](https://github.com/itopall/Q-Core/pull/389)) and closed out in
[#419](https://github.com/itopall/Q-Core/issues/419): `NewtonCg`, `TrustNcg` and
`LbfgsB` behind the unchanged `Optimizer` trait, each checked point for point against
SciPy 1.15.3 on new fixtures (`fixtures/scipy/{trust_ncg, newton_cg, lbfgsb, dcsrch}.json`,
[#393](https://github.com/itopall/Q-Core/issues/393)), in Rust and in Python. Every
existing optimizer gives the same result bit for bit, and counts per seed of existing
circuits are unchanged.

Milestone M26, noise in the games, a puzzle campaign and a dungeon rebalance, designed
in [docs/game-noise.md](docs/game-noise.md)
([#387](https://github.com/itopall/Q-Core/issues/387),
[#388](https://github.com/itopall/Q-Core/pull/388)) and closed out in
[#424](https://github.com/itopall/Q-Core/issues/424): the circuit puzzle grows into a
twelve-level campaign in four chapters whose last two levels are noisy, with every gate
costing fidelity and the win check still on exact probabilities (density matrix, no
draws); the director gains an optional decoherence strength on intent decisions; and
the dungeon uses it on storm floors, with pack strength, the Brute and a stairs heal
retuned from measured agreement, bot runs and the owner's play-test (rules 3). The guide's
Godot, director and dungeon pages describe all of it. The four M18 levels, every
decision at decoherence 0 and counts per seed of existing circuits are unchanged.

### Added

- The circuit puzzle's campaign (M26 slice 1, `docs/game-noise.md`): eight levels after
  the four of M18 (`two-coins`, `anti-bell`, `ghz`, `half-turns`, `eighth-turns`,
  `kickback`, `fragile-bell`, `fragile-ghz`), `qcore_game::chapters()` grouping all
  twelve, and noisy levels: `LevelNoise` puts a depolarizing error after every gate and
  `evaluate` then runs on the density matrix, still on exact probabilities with no draws.
  The four M18 levels keep their index and give the same results bit for bit
  ([#390](https://github.com/itopall/Q-Core/issues/390)).
- The puzzle window plays the campaign (M26 slice 2): `QCorePuzzle.chapters()` lists the
  chapters with their level ids and indices, `level_info` gains `chapter` and `noise`
  (`{}` or `{one_qubit, two_qubit}`), and `measure` on a noisy level samples the level's
  density matrix (same seed, same outcome). `qcore_game::Level::session(seed)` builds
  that session for `evaluate` and the binding alike. `examples/godot-puzzle` gets a
  level list grouped by chapter and, on noisy levels, a line naming the error per gate
  and a fidelity floor under the bars; its headless check solves all twelve levels,
  pins the losing circuit of each noisy level and the noisy `measure`. No person has
  played the window yet ([#403](https://github.com/itopall/Q-Core/issues/403)).
- Decoherence on the director's intent decisions (M26 slices 3–4):
  `Director::set_decoherence(key, d)` and `decoherence(key)` give a key a persistent
  strength `d ∈ [0, 1]`; its decisions, alone or in a pack, then draw from
  `(1 − d)·P + d/4`, the measured distribution of a two-qubit depolarizing channel,
  prepared on the same seed with the same draws. `intent_distribution` returns that
  mixture. `d = 0`, the default, keeps every decision per seed bit for bit. New free
  functions `intent_circuit_with_decoherence`, `intent_distribution_with_decoherence`,
  `decide_intent_with_decoherence`, `pack_distribution_with_decoherence` and
  `decide_pack_with_decoherence`, and errors `InvalidDecoherence` and
  `DecoherenceLengthMismatch`. The log gains a `decoherence <key> <d>` line that `replay`
  reads; the format stays `qcore-director-log 1`, so older logs still replay and a build
  without the line rejects a log holding one at that line. The Godot binding exposes
  `QCoreDirector.set_decoherence(key, d)` (`{}` / `{error}`) and `decoherence(key)`
  ([#407](https://github.com/itopall/Q-Core/issues/407),
  [#408](https://github.com/itopall/Q-Core/issues/408)).
- OpenQASM 3: `parse` reads `inf` (and `-inf`), which Qiskit writes for an infinite
  float, and `to_qasm3` writes an infinite float back as `inf`. The IR now accepts ±∞
  as a float literal or initial value (`Circuit::declare_float_var`, Python
  `Circuit.var(..., "float", math.inf)`); NaN is still refused
  ([#395](https://github.com/itopall/Q-Core/issues/395)).
- OpenQASM 3: `to_qasm3` writes a circuit that reads one of several registers whole
  (as parsed Qiskit text with registers `c`, `k` and `out` does) with one register per
  piece, `bit[3] c0; bit[1] c1; bit[1] c2;`, instead of failing, so such text
  round-trips; circuits that read no register other than the whole are written as
  before ([#396](https://github.com/itopall/Q-Core/issues/396)).
- `StopReason::StepTolerance` (Newton-CG's step test, SciPy's `xtol`; M25,
  `docs/newton-cg-lbfgsb.md` D1), reported as `"step_tolerance"` in Python. No
  optimizer stops with it yet; Newton-CG will. The groundwork for Newton-CG and
  L-BFGS-B also lands: a port of SciPy's `dcsrch` line search (MINPACK-2, D3), checked
  trial for trial against SciPy 1.15.3 within `1e-12`, and a Hessian–vector product
  that reads the lower triangle (D2). Both are internal (`dcsrch` is public only for
  the fixture tests and hidden from the docs); every existing optimizer gives the same
  result bit for bit ([#402](https://github.com/itopall/Q-Core/issues/402)).
- `qcore_rt::optimize::TrustNcg`, trust-region Newton-CG (M25, `docs/newton-cg-lbfgsb.md`
  D4): Steihaug's conjugate gradients on the Hessian from `Evaluation::hessian` (read
  only through products with its lower triangle, so it may be indefinite) inside a
  trust region with SciPy's radius update, no line search. It matches SciPy 1.15.3's
  `minimize(method="trust-ncg")` point for point within `1e-12` on six fixture cases
  (quadratics, Rosenbrock, the saddle of `x² − y² + y⁴`, a capped radius, an iteration
  limit). A cost without a Hessian fails with `HessianRequired` after one evaluation.
  Rust only for now; Python comes with the rest of M25
  ([#406](https://github.com/itopall/Q-Core/issues/406)).
- `qcore_rt::optimize::NewtonCg`, line-search Newton-CG (M25, `docs/newton-cg-lbfgsb.md`
  D3): truncated conjugate gradients on the Hessian from `Evaluation::hessian` (through
  products with its lower triangle; a negative-curvature first step falls back to
  scaled steepest descent), then the `dcsrch` line search with the strong-Wolfe search
  as the fallback, as SciPy's `_line_search_wolfe12`. It stops on the new
  `StopReason::StepTolerance` (`converged = true`), SciPy's `xtol` test, and matches
  SciPy 1.15.3's `minimize(method="Newton-CG")` point for point within `1e-12` on six
  fixture cases, including the negative-curvature and fallback ones. A cost without a
  Hessian fails with `HessianRequired` after one evaluation. `strong_wolfe_search`
  gives the same steps bit for bit. Rust only for now; Python comes with the rest of
  M25 ([#409](https://github.com/itopall/Q-Core/issues/409)).
- `qcore_rt::optimize::LbfgsB`, L-BFGS-B (M25, `docs/newton-cg-lbfgsb.md` D5): the first
  bounded quasi-Newton method, taking M22's `Bounds`. A routine-by-routine port of the
  L-BFGS-B 3.0 code SciPy 1.15.3 compiles (compact limited-memory matrices, the
  generalised Cauchy point with the reference's breakpoint heap, the subspace step with
  the 2011 correction, the `dcsrch` line search inside the box). It matches SciPy's
  `minimize(method="L-BFGS-B")` point for point within `1e-10` on eight fixture cases
  (one long unbounded Rosenbrock path within `1e-9`, its end within `1e-10`), never
  evaluates outside the box, and stops on the projected gradient, SciPy's relative
  reduction (on by default), or the iteration and evaluation limits. A start outside
  the box is `InvalidOptions`. `fixtures/scipy/lbfgsb.json` gains a case where a pair
  with `sᵀy ≤ 0` is skipped. Rust only for now; Python comes with the rest of M25
  ([#413](https://github.com/itopall/Q-Core/issues/413)).
- `qcore.minimize` gains `method="newton_cg"`, `"trust_ncg"` and `"lbfgs_b"` (M25,
  `docs/newton-cg-lbfgsb.md` D8), with the options of `NewtonCg`, `TrustNcg` and `LbfgsB`
  as keyword arguments: the first two take the `(value, gradient, hessian)` triple of
  `"newton"` and refuse `bounds` and `jac=False`; `"lbfgs_b"` takes `(value, gradient)`
  and `bounds`, and refuses `jac=False`. `OptimizeResult.reason` can be
  `"step_tolerance"`. The VQE examples (Rust and Python) run Newton-CG, trust-ncg and
  L-BFGS-B with bounds `[−π, π]`, and the guide's Optimizers and Rust pages describe
  them ([#415](https://github.com/itopall/Q-Core/issues/415)).

### Changed

- The dungeon's rules 3 (M26 slice 6, the play-test, `docs/game-noise.md` delivery
  record; `RULES_VERSION` 2 → 3, so run files saved under rules 2 are rejected at line 2
  by name): taking the stairs heals 3 HP, up to 10, after the owner found later floors
  too hard to finish. Over 200 seeds the stairs bot wins 56 runs instead of 38 and
  reaches floor 3 with 8.3 HP instead of 5.2. The headless check tests the heal and
  re-pins the seed-12 winning run
  ([#421](https://github.com/itopall/Q-Core/issues/421)).
- The dungeon's rules 2 (M26 slice 5, `docs/game-noise.md` D6; `RULES_VERSION` 1 → 2, so
  run files saved under rules 1 are rejected at line 2 by name). A sixth world factor,
  `storm` (prior 0.25): every enemy of a storm floor gets decoherence 0.4 through
  `QCoreDirector.set_decoherence` when it spawns, and the side panel names the storm.
  Both pack strengths go from 0.5 to 0.7, the lowest strength at which three guards that
  see the player all agree at least 0.7 of the time (exact, from `pack_distribution`).
  A Brute has 5 HP and 2 damage instead of 8 and 3, so a straight duel at attack 1 is
  won with 2 HP left. Over 100 seeds the stairs bot wins 20 runs instead of 11 and dies
  to a Brute 36 times instead of 53. The headless check pins a storm floor and a Brute
  duel, and its seed-42 director digest now leaves out the log's `version` line, whose
  Q-Core version had made it stale on `main`
  ([#416](https://github.com/itopall/Q-Core/issues/416)).

### Known limitations

- M25: no trust-exact or trust-krylov method; Newton-CG and trust-ncg take no bounds
  (L-BFGS-B is the only bounded quasi-Newton method). The SciPy comparison is within
  `1e-12` (`1e-10` for L-BFGS-B, `1e-9` on one long Rosenbrock path), not bitwise, and
  long Rosenbrock runs are compared only up to an iteration limit; full convergence is
  checked analytically.
- M25: as in M24, a line-search or rejected trust-region trial is evaluated in full, so
  with a cost that returns a Hessian each trial still computes it.
- M26: no person has played the puzzle window, so whether the campaign and its Noise
  chapter read to a player is unchecked; its headless check is the only evidence. The
  puzzle has only depolarizing noise per gate (no idle or readout errors) and no
  rotation gates.
- M26: the storm's decoherence 0.4 is the design's starting value, not judged on its own
  in play; the dungeon was played on Linux only, and no CI job builds the Godot binding
  or runs either headless check.

**Breaking changes** (allowed before 1.0): `qcore_game::Level` gains a public `noise`
field, so a struct literal of it needs `noise: None`. `StopReason` gains
`StepTolerance`, so an exhaustive `match` on it needs a new arm; `DirectorError` gains
`InvalidDecoherence` and `DecoherenceLengthMismatch`, so an exhaustive `match` on it
needs new arms. `SimError` and `IrError` gain no variants. The dungeon loads no run file
saved under rules 1 or 2.

## [0.17.0] — 2026-12-18

Milestone M24 ships: quantum natural gradient and damped Newton behind the `Optimizer`
trait, in Rust and in Python, with the metric tensor or Hessian handed over in
`Evaluation`. Every existing optimizer gives the same result bit for bit, and counts per
seed of existing circuits are unchanged. Like 0.16.0, it ships as prebuilt wheels and the
sdist attached to the GitHub release; nothing is published to crates.io or PyPI. The
Godot extension (`bindings/godot`) is not part of the wheels: build it from the tag (see
[docs/guide/godot.md](docs/guide/godot.md)).

Milestone M24, natural-gradient and Newton optimizers, designed in
[docs/natural-gradient-newton.md](docs/natural-gradient-newton.md)
([#368](https://github.com/itopall/Q-Core/issues/368),
[#369](https://github.com/itopall/Q-Core/pull/369)). The `Optimizer` trait is
unchanged: the cost hands the metric tensor or the Hessian over in new `Evaluation`
fields. Every existing
optimizer gives the same result bit for bit, and counts per seed of existing circuits
are unchanged.

**Breaking changes** (allowed before 1.0): `Evaluation` gains `metric` and `hessian`
fields, so a struct literal of it no longer compiles (use `value_only`,
`with_gradient`, `with_metric` or `with_hessian`); `OptimizeError` gains
`MetricRequired`, `HessianRequired` and `NotPositiveDefinite`, so an exhaustive
`match` on it needs new arms; the `DimensionMismatch` message reads "gradient, metric
or Hessian has … entries" (also in Python's `ValueError`).

### Added

- **Second-order evaluations** ([#370](https://github.com/itopall/Q-Core/issues/370),
  [#371](https://github.com/itopall/Q-Core/pull/371)): `Evaluation::{metric, hessian}` (row-major
  `P × P`, lower triangle read) with `with_metric` and `with_hessian`,
  `From<Hessian> for Evaluation`, and `qcore_rt::metric_evaluation` (value, adjoint
  gradient and metric tensor in one call). A cost that omits the matrix an optimizer
  needs fails with `MetricRequired` / `HessianRequired` after one evaluation, before
  any step. `natural_gradient` keeps its arithmetic bit for bit.
- **Quantum natural gradient** ([#372](https://github.com/itopall/Q-Core/issues/372),
  [#373](https://github.com/itopall/Q-Core/pull/373)): `Qng` behind `Optimizer`, solving
  `(g + εI) d = ∇f` by Cholesky and stepping `x − η·d`, or with `backtracking` halving
  from `η` until the Armijo condition holds; `g + εI` that is not positive definite is
  `NotPositiveDefinite`. No bounds (#368). With a fixed step it reproduces the M23
  natural-gradient example loop bit for bit, and `natural_gradient.rs` now runs on it.
- **Damped Newton** ([#374](https://github.com/itopall/Q-Core/issues/374),
  [#375](https://github.com/itopall/Q-Core/pull/375)): `Newton` behind `Optimizer`, solving
  `(H + τI) p = −∇f` with `τ` from Nocedal and Wright's Algorithm 3.3 (so every step
  descends, even where `H` is indefinite) and an Armijo search from a full step; no
  bounds. It solves a convex quadratic in one step, converges quadratically on
  Rosenbrock, passes saddles to the minima of indefinite functions, and reaches the VQE
  ground energy on `qcore_rt::hessian` in 11 iterations (`vqe.rs`).
- **Python API, examples and guide** ([#376](https://github.com/itopall/Q-Core/issues/376),
  [#377](https://github.com/itopall/Q-Core/pull/377)): `qcore.minimize(method="qng")`
  (`fun` returns `(value, gradient, metric)`) and `method="newton"` (`fun` returns
  `(value, gradient, hessian)`, so `qcore.hessian` is a valid `fun`), the matrix a
  `(P, P)` NumPy array or nested lists; `qcore.metric_evaluation`. `natural_gradient.py`
  runs on `minimize`, `vqe.py` adds a Newton run, and the expectation and Rust guide
  pages describe both methods.

### Known limitations

- QNG and Newton take no bounds; no shot-based metric or QN-SPSA, no trust-region or
  Newton-CG method, and metrics and Hessians stay exact on the state vector.
- A rejected line-search trial is evaluated in full (the cost cannot learn that only
  the value is wanted), so a QNG trial with backtracking costs a metric and a Newton
  trial a Hessian.
- On a quantum cost a line-search run at `gradient_tolerance = 1e-8` can end on
  `max_iterations` at the ground energy: the energy is then within rounding of the
  minimum and no trial passes the Armijo test. Use a looser tolerance (1e-6 in the
  tests) or read `value` rather than `converged`.

## [0.16.0] — 2026-12-17

Milestone M22 ships: Nelder–Mead, box bounds, a strong-Wolfe line search for L-BFGS,
and SPSA gain calibration and resampling, in Rust and in Python. With default options
every M14 optimizer gives the same result bit for bit, and counts per seed of existing
circuits are unchanged. Like 0.15.0, it ships as prebuilt wheels and the sdist attached
to the GitHub release; nothing is published to crates.io or PyPI. The Godot extension
(`bindings/godot`) is not part of the wheels: build it from the tag (see
[docs/guide/godot.md](docs/guide/godot.md)).

Milestone M22, optimizers beyond M14, designed in
[docs/optimizer-extensions.md](docs/optimizer-extensions.md)
([#317](https://github.com/itopall/Q-Core/issues/317),
[#320](https://github.com/itopall/Q-Core/pull/320)). Every addition is off by
default: with default options each M14 optimizer gives the same result bit for bit, and
counts per seed of existing circuits are unchanged.

**Breaking changes** (allowed before 1.0): `StopReason` gains `SimplexTolerance` and
`MaxEvaluations`, so an exhaustive `match` on it needs new arms; `GradientDescent`,
`Adam` and `Spsa` gain a `bounds` field, `Lbfgs` a `line_search` field and `Spsa`
`resamplings` and `calibration` fields, so a struct literal without
`..Default::default()` no longer compiles.

### Added

- **Box bounds** ([#350](https://github.com/itopall/Q-Core/issues/350),
  [#351](https://github.com/itopall/Q-Core/pull/351)): `Bounds` (one closed interval
  per parameter, either side open) for gradient descent, Adam and SPSA by projection;
  the cost never sees a point outside the box, the gradient tolerance reads the
  projected gradient, and a start outside the box is `InvalidOptions`. L-BFGS takes no
  bounds.
- **Nelder–Mead** ([#353](https://github.com/itopall/Q-Core/issues/353),
  [#357](https://github.com/itopall/Q-Core/pull/357)): `NelderMead` behind
  `Optimizer`, following SciPy 1.15.3's `_minimize_neldermead` step for step
  (standard and adaptive coefficients, initial simplex, bounds), checked against
  `fixtures/scipy/nelder_mead.json` within 1e-12; it stops before an evaluation that
  would pass `max_evaluations`, leaving a consistent simplex.
- **Strong-Wolfe line search for L-BFGS**
  ([#354](https://github.com/itopall/Q-Core/issues/354),
  [#355](https://github.com/itopall/Q-Core/pull/355)): `LineSearch::StrongWolfe`
  beside the Armijo default, SciPy's `scalar_search_wolfe2` with its zoom, checked
  against `fixtures/scipy/wolfe.json` (`strong_wolfe_search` is a `#[doc(hidden)]`
  hook for those tests, not stable API).
- **SPSA gain calibration and resampling**
  ([#352](https://github.com/itopall/Q-Core/issues/352),
  [#356](https://github.com/itopall/Q-Core/pull/356)): `Spsa::resamplings` averages
  `r` perturbations per step; `SpsaCalibration` (and `Spsa::calibrated`) sets `a` from
  the cost at the start so that the first step moves each parameter by about
  `target_magnitude`, from its own seeded stream so the iteration draws are unchanged.
- **Python API, VQE example and guide**
  ([#358](https://github.com/itopall/Q-Core/issues/358),
  [#359](https://github.com/itopall/Q-Core/pull/359)):
  `qcore.minimize(method="nelder_mead")`, `bounds=[(lower, upper), ...]` (`None` for an
  open side; a `ValueError` with `"lbfgs"`), `line_search="strong_wolfe"`, and SPSA's
  `resamplings`, `calibration_steps`, `target_magnitude` and `calibration_seed`;
  `reason` gains `"simplex_tolerance"` and `"max_evaluations"`. `vqe.py` and `vqe.rs`
  add a calibrated SPSA run with two resamplings, and the expectation and Rust guide
  pages describe the new options.
- SciPy reference fixtures ([#323](https://github.com/itopall/Q-Core/issues/323),
  [#325](https://github.com/itopall/Q-Core/pull/325)): `tools/gen_scipy_fixtures.py`
  writes `fixtures/scipy/nelder_mead.json` and `fixtures/scipy/wolfe.json` from the
  pinned `scipy==1.15.3` and `numpy==2.2.6`.

### Known limitations

- No COBYLA or general constraints, no CMA-ES or population optimizer, no L-BFGS-B,
  and L-BFGS takes no bounds; no adaptive shot schedule, and no optimizer consumes the
  metric tensor or the Hessian (see `docs/DESIGN.md`, known follow-ups).

## [0.15.0] — 2026-12-17

Milestones M18 to M21 and M23 ship together: the first game consumer (a Godot extension
and a circuit puzzle), the quantum director, a playable dungeon run by the director,
float variables with `Index` and loop-variable angles, and second-order gradients with
higher-accuracy time evolution. The M22 design and its SciPy fixtures are in the
repository, but the optimizers themselves are not part of this release. Counts per seed
of existing circuits are unchanged. Like 0.14.0, it ships as prebuilt wheels and the
sdist attached to the GitHub release; nothing is published to crates.io or PyPI. The
Godot extension (`bindings/godot`) is not part of the wheels: build it from the tag
(see [docs/guide/godot.md](docs/guide/godot.md)).

**Breaking changes** (allowed before 1.0): each of these adds a variant to a public
enum, so an exhaustive `match` on it needs new arms: `TrotterOrder::Suzuki`,
`AlgoError::InvalidTrotterOrder`, `SimError::{NotPositiveDefinite,
InvalidRegularization, LoopVarOutOfScope, CastOutOfRange, IndexOutOfRange}`,
`IrError::{LoopVarOutOfScope, IndexOutOfRange}`, `EvalError::{CastOutOfRange,
IndexOutOfRange}`, `ClassicalType::Float`, `UnaryOp::Negate`, `Expr::Index`,
`Target::Index` and `Angle::Loop`.

Milestone M23, second-order gradients and higher-accuracy time evolution, designed in
[docs/variational-extensions.md](docs/variational-extensions.md)
([#318](https://github.com/itopall/Q-Core/issues/318),
[#321](https://github.com/itopall/Q-Core/pull/321)). Counts per seed of existing
circuits are unchanged.

### Added

- **Hessians, metric tensor and natural gradient**
  ([#331](https://github.com/itopall/Q-Core/issues/331),
  [#335](https://github.com/itopall/Q-Core/pull/335)): `qcore_rt::hessian` (exact,
  parameter-shift on the adjoint gradient, `StateVector::adjoint_hessian`),
  `qcore_rt::parameter_shift_hessian` (second-order shift rule on the estimator, with
  standard errors), `qcore_rt::metric_tensor` (Fubini–Study metric,
  `StateVector::metric_tensor`) and `qcore_rt::natural_gradient` (Cholesky solve of
  `(g + εI) x = ∇⟨O⟩`); results are bitwise independent of the thread count.
- **Suzuki product formulas above order 2 and iterative phase estimation**
  ([#333](https://github.com/itopall/Q-Core/issues/333),
  [#340](https://github.com/itopall/Q-Core/pull/340), M23 D5–D6 in
  [docs/variational-extensions.md](docs/variational-extensions.md)):
  `TrotterOrder::Suzuki(k)` for even `4 ≤ k ≤ 12` (`MAX_SUZUKI_ORDER`), Suzuki's
  recursion over the second-order step, rotation for rotation as Qiskit's
  `SuzukiTrotter`; `iterative_phase_estimation` and `iterative_phase_estimation_from`,
  one ancilla with single-clbit corrections and the count keys of `phase_estimation`.
- **Python API, guide section and natural-gradient example**
  ([#337](https://github.com/itopall/Q-Core/issues/337),
  [#338](https://github.com/itopall/Q-Core/pull/338)): `qcore.hessian`,
  `qcore.parameter_shift_hessian`, `qcore.metric_tensor` and `qcore.natural_gradient`
  (Hessians and metrics as `(P, P)` NumPy arrays), a section in the expectation and Rust
  guide pages, and `natural_gradient.py` / `natural_gradient.rs` comparing plain and
  natural-gradient descent on the VQE ansatz; `qcore.trotter(order=4..12)` (even
  orders) and `qcore.iterative_phase_estimation` / `iterative_phase_estimation_from`.
- An Aer fixture for all of it
  ([#324](https://github.com/itopall/Q-Core/issues/324),
  [#329](https://github.com/itopall/Q-Core/pull/329)): Hessians, metric tensors,
  Suzuki states and iterative phase estimation, in
  `fixtures/aer/m23_variational_extensions.json`.

### Changed

- **Breaking:** `TrotterOrder` gains `Suzuki(k)`, so an exhaustive `match` on it needs
  an arm; an unsupported Suzuki order is the new `AlgoError::InvalidTrotterOrder`
  ([#333](https://github.com/itopall/Q-Core/issues/333)).
- `SimError` gains `NotPositiveDefinite { pivot }` and `InvalidRegularization`
  ([#331](https://github.com/itopall/Q-Core/issues/331)); an exhaustive `match` on
  `SimError` needs the two new arms.

### Known limitations

- The exact Hessian and the metric tensor run on the state vector only, and no Hessian
  or metric differentiates through measurements or control flow; no optimizer consumes
  them yet (see `docs/DESIGN.md`, known
  follow-ups).

Milestone M21, float variables, `Index` and loop-variable angles, designed in
[docs/classical-extensions.md](docs/classical-extensions.md)
([#319](https://github.com/itopall/Q-Core/issues/319),
[#322](https://github.com/itopall/Q-Core/pull/322)). Counts per seed of existing
circuits are unchanged.

### Added

- **Float variables, unary minus and `Index`**
  ([#332](https://github.com/itopall/Q-Core/issues/332),
  [#334](https://github.com/itopall/Q-Core/pull/334)): `ClassicalType::Float` (IEEE
  binary64, stored as bits), `UnaryOp::Negate`, `Expr::Index` and `Target::Index` on
  every backend and in `Session`; a float-to-`uint` cast that does not fit and a
  computed index past the width fail the run.
- **Loop-variable angles**
  ([#336](https://github.com/itopall/Q-Core/issues/336),
  [#339](https://github.com/itopall/Q-Core/pull/339)): `Angle::Loop { up, coeff,
  offset }`, bound per iteration of the enclosing `for`; the stabilizer refuses it as
  `NotClifford`.
- **OpenQASM 3**
  ([#341](https://github.com/itopall/Q-Core/issues/341),
  [#342](https://github.com/itopall/Q-Core/pull/342)): `parse` and `to_qasm3` for
  `float[64]` variables and literals (written as Python's `repr`), `-x`,
  `float[64](e)`, `u[k]`, `u[k] = e;` and the loop variable in gate angles, matching
  Qiskit's `qasm3.dumps` text.
- **Python**
  ([#343](https://github.com/itopall/Q-Core/issues/343),
  [#344](https://github.com/itopall/Q-Core/pull/344)): `Circuit.var(..., "float")`,
  float literals, `-x`, `/`, `u[k]`, `expr.negate`, `expr.index`,
  `Circuit.store(v[k], …)` and `qcore.LoopVar`; a guide section and the
  `loop_angles.py` example.
- An Aer fixture for all of it
  ([#327](https://github.com/itopall/Q-Core/issues/327),
  [#330](https://github.com/itopall/Q-Core/pull/330)).

### Changed

- In Python, a `float` in a classical expression is now a float literal: `a + 1.5`
  builds an expression and the circuit refuses it with `ValueError` when it reaches a
  store or condition, instead of raising `TypeError` at once.
- `float` and `_loop_i_<k>` are reserved variable names in OpenQASM 3 text.

### Known limitations

- The loop variable cannot enter an expression, a qubit index or `pow`, and a float
  variable cannot be a gate angle (Qiskit has neither); Qiskit 2.6.2 exports a
  negative-step `range` with a wrong end (see `docs/DESIGN.md`, known follow-ups).

Milestone M20, a playable dungeon game run by the quantum director, designed in
[docs/dungeon.md](docs/dungeon.md)
([#287](https://github.com/itopall/Q-Core/issues/287),
[#288](https://github.com/itopall/Q-Core/pull/288),
[#289](https://github.com/itopall/Q-Core/issues/289),
[#290](https://github.com/itopall/Q-Core/pull/290)): `examples/dungeon`, a small
top-down 2D roguelike in Godot 4 whose enemies' intents, floor conditions and loot
come from `qcore-director`, with a run file that replays and rejects a tampered log.

### Added

- **`QCoreDirector.stream_seed`**
  ([#291](https://github.com/itopall/Q-Core/issues/291),
  [#299](https://github.com/itopall/Q-Core/pull/299)): the keyed stream seed
  derivation is exposed to GDScript.
- **Dungeon skeleton** ([#292](https://github.com/itopall/Q-Core/issues/292),
  [#300](https://github.com/itopall/Q-Core/pull/300)): project, map generator and
  player.
- **Enemies and director decisions**
  ([#293](https://github.com/itopall/Q-Core/issues/293),
  [#301](https://github.com/itopall/Q-Core/pull/301)): enemy types whose intent comes
  from `decide` and `decide_pack`.
- **Floors, world conditions, items and loot**
  ([#294](https://github.com/itopall/Q-Core/issues/294),
  [#302](https://github.com/itopall/Q-Core/pull/302)): `generate_world` per floor and
  `roll_loot` with luck from the world.
- **View, side panel and debug overlays**
  ([#295](https://github.com/itopall/Q-Core/issues/295),
  [#303](https://github.com/itopall/Q-Core/pull/303)).
- **Run file, replay checks and tamper demo**
  ([#296](https://github.com/itopall/Q-Core/issues/296),
  [#304](https://github.com/itopall/Q-Core/pull/304)): a debug key replays the run's
  log; a scripted headless run gives the same events and decisions for the same seed.
- **Play-test and tuning** ([#297](https://github.com/itopall/Q-Core/issues/297),
  [#305](https://github.com/itopall/Q-Core/pull/305)): four recorded runs; magnitudes
  and pack strength tuned in the game, the crate's angle table and `LOOT_ANGLE` kept.
- **Game-rules version in run files**
  ([#310](https://github.com/itopall/Q-Core/issues/310),
  [#326](https://github.com/itopall/Q-Core/pull/326)): a dungeon run file records the
  game-rules version, so a file saved before a tuning change is refused with the cause
  named instead of failing replay at an input.
- **Guide page and close-out** ([#298](https://github.com/itopall/Q-Core/issues/298),
  [#306](https://github.com/itopall/Q-Core/pull/306)).

### Known limitations

- The dungeon was played by the owner on Linux only (four runs); no CI job runs its
  headless check or builds the Godot binding (see `docs/DESIGN.md`, known follow-ups).

Milestone M19, the quantum director for games, designed in
[docs/director.md](docs/director.md)
([#273](https://github.com/itopall/Q-Core/issues/273),
[#274](https://github.com/itopall/Q-Core/pull/274)): `qcore-director`, a game-agnostic
crate for keyed enemy intent, correlated packs, correlated world generation,
luck-adjusted loot rolls and a versioned replay log, exposed to GDScript through
`bindings/godot` as `QCoreDirector`. No change to the IR, to any backend, to `run` or
to the OpenQASM 3 subset; counts per seed of existing circuits are unchanged.

### Added

- **Keyed stream seeds and `prepare_distribution`**
  ([#275](https://github.com/itopall/Q-Core/issues/275),
  [#276](https://github.com/itopall/Q-Core/pull/276)): `crates/qcore-director` with
  pure keyed seed derivation (`stream_seed` through `SeededRng`) and binary-tree
  state preparation (`prepare_distribution`, up to 4 qubits / 16 outcomes, using only
  `Ry` and `CX`).
- **Enemy intent, events and packs**
  ([#277](https://github.com/itopall/Q-Core/issues/277),
  [#278](https://github.com/itopall/Q-Core/pull/278)): `Intent`, `Disposition`,
  `EventKind`, `Event`, `intent_distribution`, `decide_intent`, and correlated
  multi-enemy packs (`decide_pack`, `pack_distribution`, up to 4 members / 8 qubits)
  with commuting `Ry` events where `PlayerGone` cancels `PlayerNear` exactly.
- **World model and loot**
  ([#279](https://github.com/itopall/Q-Core/issues/279),
  [#280](https://github.com/itopall/Q-Core/pull/280)): `WorldSpec`, `Factor`, `Link`,
  `strength_for`, `generate_world` (up to 16 factors / 16 qubits), `LootTable`,
  `roll_loot` (power-of-two tables of 2–16 items) and `luck_with_world`.
- **Stateful `Director` and versioned replay log**
  ([#281](https://github.com/itopall/Q-Core/issues/281),
  [#282](https://github.com/itopall/Q-Core/pull/282)): `Director` tracking keyed
  dispositions, pending events, counters and a line-based text log (`qcore-director-log
  1`, crate version and run seed), with `Director::replay` and `Director::from_log`
  reporting any mismatch with its 1-based line number and allowing independent streams
  to be regrouped.
- **Godot binding `QCoreDirector`**
  ([#283](https://github.com/itopall/Q-Core/issues/283),
  [#284](https://github.com/itopall/Q-Core/pull/284)): `QCoreDirector` (`RefCounted`)
  in `bindings/godot` over a Godot-free `DirectorCore`, verified bit-for-bit against
  Rust and exercised in `examples/godot-puzzle/tests/headless_check.gd`.
- **Guide page and close-out** ([#285](https://github.com/itopall/Q-Core/issues/285)):
  `docs/guide/director.md`, runnable Rust example
  `crates/qcore-director/examples/director.rs` (checked by `tests/examples.rs` and
  `tools/sync_guide.py`), indicative release timings in `docs/director.md`, and
  milestone close-out.

### Changed

- **Packs copy the leader's intent**
  ([#307](https://github.com/itopall/Q-Core/issues/307)): above strength 0, each
  follower in `decide_pack` copies the leader's intent with probability `strength` and
  otherwise decides from its own disposition and events. The controlled
  `Ry(strength · π)` layer is gone: at strength 1 it gave own XOR leader, so agreement
  fell above about 0.4. Decisions per seed change for every strength above 0. Strength 0
  and 1-member packs keep their decisions, and the change is recorded in
  `docs/DESIGN.md`.

### Known limitations

- The enemy event angle table in `intent.rs` and `LOOT_ANGLE` in `loot.rs` started
  untuned; M20's play kept them (see above); replay logs are plain text only; the Godot
  binding still has no CI job and only Linux has been built and loaded (see
  `docs/DESIGN.md`, known follow-ups).

Milestone M18, the first game consumer, designed in
[docs/godot-puzzle.md](docs/godot-puzzle.md)
([#261](https://github.com/itopall/Q-Core/issues/261),
[#262](https://github.com/itopall/Q-Core/pull/262)): a Godot 4 extension that exposes
a `Session` and the rules of a circuit puzzle to GDScript, and a small playable puzzle
on top of it. No change to the IR, to any backend, to `run` or to the OpenQASM 3
subset; counts per seed of existing circuits are unchanged.

### Added

- **`qcore-game`** ([#263](https://github.com/itopall/Q-Core/issues/263),
  [#264](https://github.com/itopall/Q-Core/pull/264)): the puzzle rules as plain Rust:
  `Gate`, `Board`, `Level` and `evaluate`, which decides a win from the exact
  probabilities, not from sampled counts, and four levels (Flip, Coin, Bell,
  Interference).
- **Godot extension** ([#265](https://github.com/itopall/Q-Core/issues/265),
  [#266](https://github.com/itopall/Q-Core/pull/266)): `bindings/godot` (own manifest,
  outside the workspace, `godot` 0.5.6 which is MPL-2.0) with the classes `QCoreSession`
  and `QCorePuzzle`; results equal the Rust API bit for bit for the same seed.
- **Godot puzzle project** ([#267](https://github.com/itopall/Q-Core/issues/267),
  [#268](https://github.com/itopall/Q-Core/pull/268)): `examples/godot-puzzle` and a
  headless check that solves every level through the extension in Godot 4.8.
- **Guide page** ([#269](https://github.com/itopall/Q-Core/issues/269)):
  `docs/guide/godot.md`.

### Known limitations

- No person has played the puzzle window yet; only Linux was built and loaded; no CI
  job builds the binding (see `docs/DESIGN.md`, known follow-ups).

## [0.14.0] — 2026-12-15

Milestone M17, the reference algorithm library, designed in
[docs/algorithms.md](docs/algorithms.md)
([#243](https://github.com/itopall/Q-Core/issues/243),
[#244](https://github.com/itopall/Q-Core/pull/244)): `qcore-algo` gains Simon's
algorithm, amplitude estimation and order finding with Shor's factoring for small N,
each with its classical post-processing and a Python surface. No change to the IR, to
any backend, to `run` or to the OpenQASM 3 subset; counts per seed of existing circuits
are unchanged. Like 0.13.0, it ships as prebuilt wheels and the sdist attached to the
GitHub release; nothing is published to crates.io or PyPI.

### Added

- **Start-state hook for phase estimation** ([#245](https://github.com/itopall/Q-Core/issues/245)):
  `phase_estimation_powers_from(m, prep, powers)` prepares the target register with a
  caller-supplied circuit before the controlled powers.
- **Simon's algorithm** ([#247](https://github.com/itopall/Q-Core/issues/247)):
  `simon(n, secret)` builds the circuit for the oracle `f(x) = x XOR x_j * secret`, and
  `simon_recover(n, samples)` recovers the hidden string by elimination over GF(2); a
  zero secret is `AlgoError::ZeroSecret`. Checked against analytic values and an Aer
  fixture.
- **Amplitude estimation** ([#248](https://github.com/itopall/Q-Core/issues/248)):
  `good_state_oracle`, `grover_operator`, `grover_power`, `amplitude_estimation` (on
  phase estimation) and `amplitude_from_bits`, plus `mlae`, a pure maximum-likelihood
  estimator of `(k, shots, hits)` with a Cramér–Rao standard error. `AlgoError` gains
  `EmptyData`, `ZeroShots` and `HitsExceedShots`.
- **Order finding and Shor** ([#249](https://github.com/itopall/Q-Core/issues/249)):
  `modular_multiplier`, `order_finding`, `order_from_bits` (continued fractions),
  `factors_from_order` and `default_evaluation_qubits`, factoring 15, 21 and 35 in the
  tests; the retry loop over bases lives in the example. `AlgoError` gains
  `InvalidModulus`, `InvalidBase` and `NotCoprime`, so exhaustive matches need new arms.
- **Python** ([#253](https://github.com/itopall/Q-Core/issues/253)): all thirteen
  functions in `qcore`, with stubs, a guide page
  ([Algorithms](docs/guide/algorithms.md)) and the examples `simon.py`,
  `amplitude_estimation.py` and `shor.py`.

## [0.13.0] — 2026-12-14

Milestone M16, classical state shared across `Session` calls, designed in
[docs/session-state.md](docs/session-state.md)
([#227](https://github.com/itopall/Q-Core/issues/227),
[#228](https://github.com/itopall/Q-Core/pull/228)): a session can own a clbit
register and M15 variables kept across `apply` / `apply_on` calls, written by
measurements and `Store`, read by conditions and readable and settable between calls,
on every session engine, with and without noise, and in Python. Like 0.12.0, it ships
as prebuilt wheels and the sdist attached to the GitHub release; nothing is published
to crates.io or PyPI.

**Reproducibility.** Counts per seed of existing circuits equal 0.12.0's on every
backend, with one exception from the #235 fix: a state-vector run whose noise is
sampled during the run (Kraus channels, or gate errors and a loop) that reaches a
register read straight from the end of a nested block while ops are held back now runs
them first, so its counts can change. Sessions that do not share state are unchanged.
A circuit split across calls with shared state gives the same outcomes, register,
variables and state per seed as the whole circuit in one call, bitwise noiseless with
fusion off on every engine and on the density matrix with gate noise only; with fusion
on the state agrees within 1e-12; under noise the outcome distribution agrees within
5σ, since a split run takes the same draws in another order. Runs stay bitwise
independent of the thread count, blocking and remapping, now also in the state a run
that fails part-way leaves (#231).

### Added

- **Shared classical state in `Session`** ([#229](https://github.com/itopall/Q-Core/issues/229)),
  designed in [docs/session-state.md](docs/session-state.md): after
  `Session::share_classical` (or `share_classical_of`) a session owns a clbit register
  and M15 variables that persist across `apply` / `apply_on` calls whose clbits and
  variable declarations match them; `circuit`, `register`, `set_register`, `value` and
  `set_value` read and write them between calls, and a failed call leaves them as they
  were. Each engine (`StateVector`, `DensityMatrix`, `MpsState`, `StabilizerState`)
  gains `run_circuit_carrying` / `run_circuit_with_noise_carrying`, which take the
  register and the variable values by `&mut`; `run_circuit` and
  `run_circuit_with_noise` are those entries with a zero register and the initial
  values, so counts and outcomes per seed of existing circuits and of sessions without
  shared state are unchanged. `SimError` gains `ClassicalStateMismatch` and
  `ValueOutOfRange`, so exhaustive matches need new arms.
- **Shared classical state in Python** ([#233](https://github.com/itopall/Q-Core/issues/233)):
  `Session.share(template)` (or `share(clbits=n)`) gives a session a register and
  variables kept across `apply` calls; `Session.circuit()` builds the next call with
  the shared clbits and variables, and `register`, `set_register`, `value` and
  `set_value` read and write them between calls (`ValueError` on a mismatch or a
  value that does not fit). New guide section "Keeping a score" in
  [Interactive sessions](docs/guide/sessions.md) and the example
  `bindings/python/examples/session_score.py`.

### Fixed

- A run that fails part-way (`SimError::LoopLimit`, `SimError::DivisionByZero`) on a
  `StateVector` or `DensityMatrix` with cache blocking or remapping in use (a register
  wider than `block_qubits`, by default 16 qubits) now applies the kernels still
  waiting in its blocked run before it returns the error. Before, they stayed queued
  and the next run applied them, so the state a failed run left depended on the block
  size, and a state vector's reads and `measure` skipped them until then.
  ([#231](https://github.com/itopall/Q-Core/issues/231))
- A state-vector run or session whose noise is sampled during the run (Kraus channels,
  or gate errors and a loop) now runs the ops it holds back (gates, measurements,
  sampled Pauli errors) before every read of the register. Before, a read reached
  straight from the end of a nested block (the enclosing `while` check, the block,
  switch or store after a block, the first block of a `for` body's next iteration,
  the op after a `break`, the check after a `continue`) ran without them, so it could
  read a measurement too late: `x q0; while (c0 == 0) { if (c1) {} else { measure q0
  -> c0 } }` looped until `LoopLimit` instead of stopping after one iteration, and an
  error at such a read dropped the held-back ops. Counts per seed change only for
  circuits that reach such a read while ops are held back.
  ([#233](https://github.com/itopall/Q-Core/issues/233) found it,
  [#235](https://github.com/itopall/Q-Core/issues/235))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M16: a session
shares clbits by index (a call uses a prefix of the register) and `bool` / `uint[n]`
variables only; `Session::measure` and `reset` never write into the shared register;
under noise a split run's outcomes per seed differ from the whole circuit's and agree
only in distribution; `run` / `run_on` and the OpenQASM 3 subset have no shared state.
The limitations listed for 0.12.0 still apply.

## [0.12.0] — 2026-12-14

Milestone M15, classical variables and expressions, designed in
[docs/classical-variables.md](docs/classical-variables.md)
([#207](https://github.com/itopall/Q-Core/issues/207),
[#208](https://github.com/itopall/Q-Core/pull/208)): typed `bool` and `uint[n]`
variables, a `Store` op, and expressions over clbits, registers, variables and
literals as `if`, `while` and `switch` conditions, in the IR, on every backend, in the
OpenQASM 3 subset and in Python. Like 0.11.0, it ships as prebuilt wheels and
the sdist attached to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** Counts per seed of circuits without variables equal 0.11.0's on
every backend: no kernel, sampler or RNG use changed. A run with variables is bitwise the
straight-line circuit of its path and independent of the thread count, fusion, blocking
and remapping; variables are not in the counts and reset on every run and every
`Session::apply`. Matches Aer's `density_matrix` method within 1e-10 and the trajectory
backends within 5σ on the M15 fixture cases.

### Added

- **IR** ([#213](https://github.com/itopall/Q-Core/issues/213)): `ClassicalType`
  (`Bool`, `Uint(1..=64)`), `Var`, `Expr` with Qiskit's typing rules, `Target`,
  `Op::Store`, `Circuit::declare_var` / `vars` / `store`, and one evaluator with
  wrapping `Uint` arithmetic, logical shifts, division rounding toward zero and a
  zero-divisor error.
- **Execution** ([#215](https://github.com/itopall/Q-Core/issues/215)): every backend
  (state vector, density matrix, MPS, stabilizer) runs `Store`, expression conditions
  and expression `switch` values; the variables are part of the cursor, so a run with
  variables is bitwise the straight-line circuit of its path and independent of the
  thread count, fusion, blocking and remapping. `SimError::DivisionByZero` reports a
  zero divisor. Variables are reset on every `Session::apply`. The OpenQASM 3 forms and
  Python come in the next changes.
- **OpenQASM 3** ([#217](https://github.com/itopall/Q-Core/issues/217)): `parse` reads
  `bool b;` / `uint[n] u;` declarations (Qiskit's declare-then-assign form as initial
  values), assignments to variables, clbits and registers, expressions with the spec's
  precedence and `bool(e)` / `uint[n](e)` casts, expression conditions and expression
  `switch` values; `to_qasm3` writes them back as Qiskit's `dumps` does. The text
  Qiskit wrote for every M15 fixture case parses and matches Aer. `input uint[n]` stays
  an error.
- **Python** ([#219](https://github.com/itopall/Q-Core/issues/219)): `Circuit.var`,
  `Circuit.vars`, `Circuit.store` and `Circuit.body`; the `Var` and `Expr` classes with
  Python operators (`n + 1`, `a & b`, `~a`, `a << 1`, `n < 3`, `n == 3`) and the
  Qiskit-named constructors as `qcore.expr`; `if_else`, `while_loop` and `switch` take an
  expression. Every comparison builds an expression, so an `Expr` has no truth value.
  Guide section and example.
- **Breaking** (the release notes of 0.12.0 repeat this): `Condition` is an enum
  (`Register { clbits, value }` and `Expr`), so code that read its fields matches the
  variant; `Condition::holds` is `Condition::eval`; `Op::Switch` holds `value: Value`
  instead of `clbits`; `Op`, `IrError` and `SimError` gained variants, so exhaustive
  matches need new arms; `Frames::next` and the cursors' `advance` are crate-private.

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M15: variables are
`bool` or `uint[n]` (n ≤ 64) only, with no floating-point, angle or signed types; they are
circuit-wide, not scoped to a block, and are not shared across `Session::apply` calls;
there is no measurement directly into a variable, no bit indexing or slicing, and
`input uint[n]` is an error. In Python, every comparison builds an expression, so an
`Expr` has no truth value and no hash. The limitations listed for 0.11.0 still apply.

## [0.11.0] — 2026-12-13

Milestone M14, optimizers for variational algorithms, designed in
[docs/optimizers.md](docs/optimizers.md)
([#195](https://github.com/itopall/Q-Core/issues/195),
[#196](https://github.com/itopall/Q-Core/pull/196)): gradient descent with momentum,
Adam, L-BFGS and SPSA behind one `Optimizer` interface, the Python `qcore.minimize`,
and the VQE examples moved onto them. Like 0.10.0, it ships as prebuilt wheels and
the sdist attached to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** No existing kernel, sampler or RNG use changed, so counts per seed
of every existing circuit equal 0.10.0's on every backend. Every optimizer is
single-threaded sequential `f64` arithmetic: the same cost function, start and options
give the same result bit for bit, and SPSA's only randomness is its own `SeededRng`
seed. No existing enum gained a variant; `OptimizeError` is a new type.

### Added

- **Optimizers.** `qcore_rt::optimize`
  (`crates/qcore-rt/src/optimize.rs`) with the `Optimizer` trait
  (`minimize(&self, cost, start) -> Result<OptimizeResult, OptimizeError<E>>`), where
  `cost` is a closure returning an `Evaluation` (a value and an optional gradient), and
  four implementations: `GradientDescent` (heavy-ball momentum), `Adam` (bias-corrected),
  `Lbfgs` (two-loop recursion, Armijo backtracking, pairs kept only when `sᵀy > 0`) and
  `Spsa` (Spall's gains, Rademacher draws from `SeededRng`; two values per step and no
  gradient, so it runs on shot-based estimates). `OptimizeResult` carries `x`, `value`,
  `iterations`, `evaluations`, `converged`, a `StopReason` and the per-iteration
  history ([#197](https://github.com/itopall/Q-Core/issues/197),
  [#198](https://github.com/itopall/Q-Core/pull/198)).
- **Python and the VQE examples.** `qcore.minimize(fun, x0, method="lbfgs", jac=None,
  **options)` returns a frozen `OptimizeResult` (`x` as a NumPy array); `fun` may return
  a float or a `(value, gradient)` pair, so `lambda x: qcore.gradient(...)` is a valid
  cost. The Rust and Python VQE examples run L-BFGS on exact gradients (to −√2 within
  1e-6) and SPSA on 4000-shot estimates (within 5σ), and the guide has an Optimizers
  section ([#199](https://github.com/itopall/Q-Core/issues/199),
  [#200](https://github.com/itopall/Q-Core/pull/200)).

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M14: the
optimizers have no bounds or constraints and no global search (COBYLA, Nelder–Mead,
CMA-ES); L-BFGS uses an Armijo backtracking line search, not strong Wolfe, and stops
with `MaxIterations` when no step is accepted; SPSA has no tolerance stop and no gain
calibration or resampling; shot counts are the cost function's business, with no
adaptive schedule; and `OptimizeResult.history` is always kept. The limitations listed
for 0.10.0 still apply, except that an optimizer library now exists.

## [0.10.0] — 2026-12-13

Milestone M13, variational and time-evolution algorithms, designed in
[docs/variational.md](docs/variational.md)
([#179](https://github.com/itopall/Q-Core/issues/179),
[#180](https://github.com/itopall/Q-Core/pull/180)): exact adjoint and shot-based
parameter-shift gradients of expectation values, first- and second-order Trotter
circuits for `e^{-iHt}`, controlled circuits and quantum phase estimation, a small VQE
example and the Python API for them, checked against Qiskit Aer. Like 0.9.0, it ships
as prebuilt wheels and the sdist attached to the GitHub release; nothing is published
to crates.io or PyPI.

**Reproducibility.** No existing kernel, sampler or RNG use changed, so counts per seed
of every existing circuit equal 0.9.0's on every backend. `SimError` and `AlgoError` are
not `#[non_exhaustive]`: Rust code that matches them exhaustively needs arms for
`SimError::InvalidParameters` and `AlgoError::{ZeroSteps, RegisterMismatch,
NotControllable}`.

### Added

- **Adjoint and parameter-shift gradients.** In `qcore-sim`,
  `StateVector::adjoint_gradient(circuit, observable, values, options) -> Result<Gradient, SimError>`
  (`crates/qcore-sim/src/statevector/gradient.rs`) computes exact gradients via
  Jones–Gacon adjoint differentiation, one op at a time, bitwise independent of thread
  count and SIMD, returning `Gradient { value, gradient }` (re-exported from
  `qcore_sim`) and adding `SimError::InvalidParameters(IrError)`. In `qcore-rt`
  (`crates/qcore-rt/src/gradient.rs`),
  `gradient(circuit, observable, values) -> Result<Gradient, SimError>` wraps adjoint
  differentiation, and
  `parameter_shift(backend, circuit, observable, values, shots, seed, options) -> Result<ShiftGradient, EstimateError>`
  returns `ShiftGradient { gradient, std_errors }`, drawing seeds from one `SeededRng`
  in occurrence order and applying noise through the backend
  ([#183](https://github.com/itopall/Q-Core/issues/183),
  [#184](https://github.com/itopall/Q-Core/pull/184)).
- **Trotter evolution, controlled circuits and phase estimation.** In `qcore-algo`:
  `trotter(observable, time, steps, order)` and
  `append_trotter(c, qubits, observable, time, steps, order, control)` with
  `TrotterOrder::{First, Second}` (identity terms are dropped by `trotter` and applied
  as `Phase(−c_I·t)` on the control by `append_trotter`); `controlled(circuit)` and
  `append_controlled(c, unitary, control, targets)`;
  `phase_estimation(num_evaluation, unitary)`,
  `phase_estimation_powers(num_evaluation, powers)` and
  `phase_from_bits(bits, num_evaluation)`, using Qiskit's layout (evaluation qubit 0 is
  the most significant bit, so count keys equal Qiskit's). New `AlgoError` variants:
  `ZeroSteps`, `RegisterMismatch { expected, got }` and `NotControllable { index }`.
  Also corrected `docs/variational.md` D5: the swap-free inverse QFT is applied to the
  evaluation qubits in reverse order
  ([#185](https://github.com/itopall/Q-Core/issues/185),
  [#186](https://github.com/itopall/Q-Core/pull/186)).
- **Python API, VQE examples and user guide.** `qcore.gradient`,
  `qcore.parameter_shift`, `qcore.trotter`, `qcore.controlled`,
  `qcore.phase_estimation`, `qcore.phase_estimation_powers` and
  `qcore.phase_from_bits`; VQE examples `crates/qcore-rt/examples/vqe.rs` and
  `bindings/python/examples/vqe.py`; and new Gradients
  ([docs/guide/expectation.md](docs/guide/expectation.md)) and VQE
  ([docs/guide/rust.md](docs/guide/rust.md)) sections in the user guide
  ([#187](https://github.com/itopall/Q-Core/issues/187),
  [#188](https://github.com/itopall/Q-Core/pull/188)).
- **Aer fixtures for M13** (`fixtures/aer/m13_variational.json`, Qiskit 2.6.2, Aer
  0.17.2): gradients from exact parameter-shift on Aer's statevector (adjoint within
  1e-10, parameter-shift within 5σ), Trotter states of `PauliEvolutionGate` with
  `LieTrotter` / `SuzukiTrotter(order=2)` within 1e-10, and QPE probabilities within
  1e-10 and counts within 5σ
  ([#181](https://github.com/itopall/Q-Core/issues/181),
  [#182](https://github.com/itopall/Q-Core/pull/182)).

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M13: exact
gradients run on the state vector only (adjoint differentiation; no exact gradient on
MPS, stabilizer or density matrix), shot-based gradients run through the estimator
(`parameter_shift`), and neither supports measurements, resets or control flow;
Trotter formulas are order 1 and 2 only; the IR has no global phase (identity terms
are dropped by `trotter`, and applied as `Phase` on the control by `append_trotter`);
`phase_estimation` repeats the controlled unitary `2^j` times (use
`phase_estimation_powers` for cheaper powers); and there is no optimizer library. The
limitations listed for 0.9.0 still apply.

## [0.9.0] — 2026-12-12

Milestone M12, classical control flow, designed in
[docs/control-flow.md](docs/control-flow.md)
([#163](https://github.com/itopall/Q-Core/issues/163),
[#164](https://github.com/itopall/Q-Core/pull/164)): `while` loops, `for` loops over
constant integer ranges, `switch` on a register value, and `break` / `continue` —
repeat-until-success, repeated syndrome rounds, syndrome decoders — on every backend,
in sessions, in OpenQASM 3 and in Python, checked against Qiskit Aer. Like 0.8.0, it
ships as prebuilt wheels and the sdist attached to the GitHub release; nothing is
published to crates.io or PyPI.

**Reproducibility.** Every circuit without loops or switches gives the same counts per
seed as in 0.8.0 on every backend (M11 conditions included). `Op`, `IrError` and
`SimError` are not `#[non_exhaustive]`: Rust code that matches them exhaustively needs
arms for `Op::While`, `Op::For`, `Op::Switch`, `Op::Break`, `Op::Continue`, the new
`IrError` variants (`ZeroStep`, `TooManyIterations`, `DuplicateCaseValue`,
`CaseValueOutOfRange`, `JumpOutsideLoop`) and the new `SimError` variants (`LoopLimit`,
`JumpOutsideLoop`). `SimOptions` and `OutcomeAverage` have public fields without
`#[non_exhaustive]`: Rust code that builds them with struct literals without
`..Default::default()` needs the new `max_while_iterations` and `dropped` fields.

### Added

- **Loops, switches and jumps in the IR and on every backend.** `Op::While { condition, body }`,
  `Op::For { range, body }` with `LoopRange { start, stop, step }` (`stop` exclusive,
  at most `MAX_FOR_ITERATIONS` = 2^32 iterations),
  `Op::Switch { clbits, cases, default }` with `Case { values, body }`, `Op::Break`
  and `Op::Continue`, together with `Circuit::while_loop`, `for_loop`, `switch`,
  `loop_body`, `is_loop_body`, `has_loops`, `empty_like` and `Op::is_control_flow`,
  on the state vector, MPS, density matrix and stabilizer (Clifford bodies) backends
  and in sessions. Circuits with loops and gate errors run through the trajectory path,
  drawing gate errors when their op runs. New `IrError` variants: `ZeroStep`,
  `TooManyIterations`, `DuplicateCaseValue`, `CaseValueOutOfRange`, `JumpOutsideLoop`;
  new `SimError` variants: `LoopLimit { max }`, `JumpOutsideLoop`
  ([#167](https://github.com/itopall/Q-Core/issues/167),
  [#168](https://github.com/itopall/Q-Core/pull/168)).
- **OpenQASM 3 control flow.** `parse` reads `while`, `for int _ in [a:b]` and
  `[a:s:b]` (inclusive end), `switch` (with the `int switch_dummy;` declaration and
  assignment pattern `qiskit.qasm3.dumps` writes), `break` and `continue`
  ([#169](https://github.com/itopall/Q-Core/issues/169),
  [#170](https://github.com/itopall/Q-Core/pull/170)); `to_qasm3` writes them back in
  the same form, requiring each `switch` to read either the whole register or a single
  clbit ([#171](https://github.com/itopall/Q-Core/issues/171),
  [#172](https://github.com/itopall/Q-Core/pull/172)).
- **Python control-flow API.** `Circuit.while_loop`, `for_loop`, `switch`,
  `break_loop`, `continue_loop`, `Circuit.loop_body` (`staticmethod`) and
  `is_loop_body` ([#171](https://github.com/itopall/Q-Core/issues/171),
  [#172](https://github.com/itopall/Q-Core/pull/172)).
- **Aer fixtures for M12** (`fixtures/aer/m12_control_flow.json`): repeat-until-success
  with `while`, repeated bit-flip syndrome rounds with `for`, and a `switch` syndrome
  decoder, noiseless and noisy ([#165](https://github.com/itopall/Q-Core/issues/165),
  [#166](https://github.com/itopall/Q-Core/pull/166)); Q-Core matches them within 1e-10
  via `outcome_average` and within 5σ on shots
  ([#169](https://github.com/itopall/Q-Core/issues/169),
  [#170](https://github.com/itopall/Q-Core/pull/170)).

### Changed

- **`OutcomeAverage::dropped` and Python `qcore.outcome_average`.** Inside a `while`
  loop, `outcome_average` drops branches whose absolute probability is ≤ 1e-15
  (`DensityMatrix::NEGLIGIBLE_PATH`) and reports their total probability in the new
  `OutcomeAverage::dropped` field
  ([#169](https://github.com/itopall/Q-Core/issues/169),
  [#170](https://github.com/itopall/Q-Core/pull/170)). **Breaking change in Python:**
  `qcore.outcome_average` now returns `(rho, probabilities, dropped)` instead of 2
  values ([#171](https://github.com/itopall/Q-Core/issues/171),
  [#172](https://github.com/itopall/Q-Core/pull/172)).
- **`SimOptions::max_while_iterations`.** `SimOptions` gains `max_while_iterations`
  (default `DEFAULT_MAX_WHILE_ITERATIONS` = 2^20); MPS and stabilizer use
  `DEFAULT_MAX_WHILE_ITERATIONS`. A `while` loop that runs more iterations than
  the limit fails with `SimError::LoopLimit { max }` ([#167](https://github.com/itopall/Q-Core/issues/167),
  [#168](https://github.com/itopall/Q-Core/pull/168)).

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M12: `for`
loops have no loop variable; classical arithmetic and `Store`/`Var` are not
supported; `while` loops run at most `max_while_iterations` iterations; inside
`outcome_average`, `while` branches with probability ≤ 1e-15 are dropped and
reported in `dropped`. The limitations listed for 0.8.0 still apply, except that
the IR and the OpenQASM subset now support `while`, `for`, `switch`, `break` and
`continue`.

## [0.8.0] — 2026-12-06

Milestone M11, classical feed-forward (dynamic circuits), designed in
[docs/dynamic-circuits.md](docs/dynamic-circuits.md)
([#145](https://github.com/itopall/Q-Core/issues/145),
[#148](https://github.com/itopall/Q-Core/pull/148)): ops conditioned on measured bits
in one circuit — teleportation corrections, syndrome correction, repeat-until-success
rounds — on every backend, in sessions, in OpenQASM 3 and in Python, checked against
Qiskit Aer, plus an exact, sampling-free output for such circuits. Like 0.7.0, it
ships as prebuilt wheels and the sdist attached to the GitHub release; nothing is
published to crates.io or PyPI.

**Reproducibility.** Every circuit without a conditional block gives the same counts
per seed as in 0.7.0 on every backend (checked bitwise on 4 080 shot sets across
backends, options and noise models, [#154](https://github.com/itopall/Q-Core/pull/154)).
In a circuit with a conditional block, readout errors are drawn right after each
measurement instead of at the end of the shot, so a condition reads the bit as read,
as Aer does. `Op`, `IrError` and `SimError` are not `#[non_exhaustive]`: Rust code
that matches them exhaustively needs arms for `Op::IfElse`, the new `IrError`
variants (`EmptyCondition`, `ConditionTooWide`, `DuplicateClbit`,
`ConditionValueOutOfRange`, `NestingTooDeep`) and `SimError::TooManyBranches`.

### Added

- **Conditional blocks.** `Op::IfElse { condition, then_ops, else_ops }` with a
  `Condition` on one clbit or a register (bit `k` of the value is `clbits[k]`, as
  Qiskit compares a register with an integer), `Circuit::if_else`, nested up to 16
  levels, on the state vector, MPS, density matrix and stabilizer (Clifford bodies)
  backends, in sessions and in `run_auto`. Shots share work in the outcome tree; a
  conditioned run applies exactly the kernels of the straight-line circuit of its
  path. Errors on a body that does not run do not apply
  ([#151](https://github.com/itopall/Q-Core/issues/151),
  [#154](https://github.com/itopall/Q-Core/pull/154)).
- **Exact output of dynamic circuits.** `DensityMatrix::outcome_average`,
  `qcore_rt::outcome_average` and Python `qcore.outcome_average(circuit, noise=None)`
  walk every outcome of the measurements and readout errors and return each final
  register's probability and the averaged density matrix, without sampling (at most
  14 qubits and 2^16 outcome paths by default)
  ([#152](https://github.com/itopall/Q-Core/issues/152),
  [#155](https://github.com/itopall/Q-Core/pull/155)).
- **OpenQASM `if` / `else`.** `parse` / `from_qasm3` read `if (…) … else …` with
  conditions `c[i]`, `!c[i]`, `c[i] == 1`, `reg == k` and `&&` of terms, as
  `qiskit.qasm3.dumps` writes them ([#152](https://github.com/itopall/Q-Core/issues/152)); `to_qasm3`
  writes blocks back ([#153](https://github.com/itopall/Q-Core/issues/153)).
- **Python `Circuit.if_else(condition, then_body, else_body=None)`**, with
  `condition` `(clbit, value)` or `([clbits], value)` and bodies as circuits
  ([#153](https://github.com/itopall/Q-Core/issues/153)).
- **Aer fixtures for M11** (`fixtures/aer/m11_feed_forward.json`): teleportation, a
  repeat-until-success round and a bit-flip code with syndrome correction, noiseless
  and noisy; Q-Core matches them within 1e-10 exactly and within 5σ on shots
  ([#149](https://github.com/itopall/Q-Core/issues/149),
  [#150](https://github.com/itopall/Q-Core/pull/150)).

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). New with M11: classical
control stops at `if` / `else` — no `while`, `for`, `switch` or classical arithmetic
in the IR or the OpenQASM subset — and a session has no register shared across
`apply` calls; `outcome_average` walks every outcome path, so it is limited to 14
qubits and 2^16 paths by default. The limitations listed for 0.7.0 still apply,
except that the OpenQASM subset now reads and writes `if` / `else`.

## [0.7.0] — 2026-12-05

Milestone M10, scale for algorithms and large simulations: MPS observables wider
than 64 qubits, estimator shot allocation by variance and largest-first grouping,
and `method="auto"` keeping the MPS work when the bond cap binds late under gate
noise. After it, the known follow-ups: noisy gates fold into superoperator passes on
the density matrix, the Python stub docstrings are generated from one source, and
two candidates were measured and recorded as not adopted. Like 0.6.0, it ships as
prebuilt wheels and the sdist attached to the GitHub release; nothing is published to
crates.io or PyPI.

**Reproducibility.** `run_auto` / `method="auto"` changes counts per seed for one
case: 21–24 qubits under gate noise, when the MPS bond cap first binds after the
first shot. 0.6.0 then returned state-vector counts; now it returns MPS counts and
reports `mps`, and an explicit `method="mps"` run still reproduces them. On the
density matrix with gate noise and fusion on (the default), ρ changes by rounding
(about 10⁻¹⁷ per entry), which can in rare cases move a sampled outcome; with
`fuse=False` ρ is bitwise as in 0.6.0. Every other circuit, noise model and method
gives the same counts as in 0.6.0, and the estimator's defaults give the same
estimates per seed. `SimError` and `IrError` are unchanged; Rust code that builds or
copies an `Estimate` or matches `EstimateError::TooFewShots` by its fields needs the
new `group_shots` and `groups` fields (see Changed).

### Changed

- **Faster noisy density-matrix runs.** With fusion on, consecutive noisy one-qubit
  gates on a qubit multiply into one superoperator pass, and a noisy `cx`, `cz`,
  `swap` or `cp` folds its gate and the waiting one-qubit superoperators into its
  error's 16×16 pass. On the benchmark circuits, noisy random circuits take about
  60 % less time (about as long as noiseless ones from 10 qubits) and the noisy QFT,
  where the 16×16 error pass dominates, 35 % less at 10 qubits and a few percent at
  12; results change by rounding only (see Reproducibility).
  ([#139](https://github.com/itopall/Q-Core/issues/139),
  [#142](https://github.com/itopall/Q-Core/pull/142))
- **`method="auto"` keeps the MPS shots when the cap binds late under gate noise.**
  The shot that first needs more than the cap `2^(⌊n/2⌋ − 5)` reruns from its own
  generator state at 1.5 × the cap, and so do the remaining shots; a bind at the
  first shot or at the raised cap, or shots that cost on average more than two shots
  at the cap (`(χ / cap)³` each), still falls back to the state vector. On Ising
  circuits with depolarizing noise near the cap at 21–24 qubits, runs that used to
  fall back now take 0.16–0.50× the time (`docs/benchmarks/auto-backend.md`, "Late
  binds"). Without gate noise the rule is unchanged. Rust:
  `qcore_sim::auto::run_capped_mps`. ([#127](https://github.com/itopall/Q-Core/issues/127),
  [#132](https://github.com/itopall/Q-Core/pull/132))
- **Estimator results.** The defaults (`"equal"`, `"term_order"`) give the same
  estimates per seed as 0.6.0. Rust: `Estimate` gains `group_shots: Vec<usize>` and
  is no longer `Copy`; `EstimateError::TooFewShots` gains a `groups` field.
  ([#125](https://github.com/itopall/Q-Core/issues/125))
- **Python stub docstrings are generated.** `bindings/python/src/lib.rs` is now the
  only source of the public docstrings: `tools/sync_stub_docs.py` writes them into
  `__init__.pyi`, and a test fails when the stub is stale (before, both copies were
  edited by hand and compared by a test). No runtime behaviour or result changes.
  ([#135](https://github.com/itopall/Q-Core/issues/135),
  [#136](https://github.com/itopall/Q-Core/pull/136))

### Added

- **MPS observables wider than 64 qubits.** MPS sessions take dense or sparse Pauli
  terms of any width in `Session::expectation_labels` and `expectation_sparse`, and
  Python `Session.expectation` and `expectation_values` (before, past 64 qubits only
  stabilizer sessions did): each label is contracted site by site on the MPS, so
  correlators and energies on chains of hundreds of sites work. Results of at most 64
  qubits are bitwise unchanged. ([#126](https://github.com/itopall/Q-Core/issues/126),
  [#130](https://github.com/itopall/Q-Core/pull/130))
- **Estimator shot allocation and term grouping**
  ([#125](https://github.com/itopall/Q-Core/issues/125),
  [#131](https://github.com/itopall/Q-Core/pull/131)).
  `qcore.estimate(..., allocation=, grouping=)` and Rust `estimate_with_options` with
  `EstimateOptions { allocation, grouping }`. `allocation="variance"` takes `shots`
  as the total and splits it by each group's standard deviation from a pilot round;
  `"weighted"` splits it by `Σ |coeff|`. `grouping="largest_first"` groups terms by
  decreasing `|coeff|`. On H₂, XXZ, Ising and random Hamiltonians the pilot split
  lowers the variance at the same total, to as little as 0.36×, and never raises it
  (`docs/benchmarks/estimator-allocation.md`, `tools/estimator_allocation.py`). The
  result gains `group_shots`, the shots each group ran.

### Documentation

- **Measured, not adopted: late binds without gate noise.** Keeping the MPS shots of
  a late bind under mid-circuit measurement and running the rest on the state vector
  saves only the state-vector time of the kept shots (0.80× at 13 of 64 shots on an
  Ising circuit, 0.98–1.00× where the outcome tree already shares the work) and would
  make counts equal an explicit state-vector run only up to rounding at a draw; the
  rule is unchanged (`docs/benchmarks/auto-backend.md`).
  ([#137](https://github.com/itopall/Q-Core/issues/137),
  [#138](https://github.com/itopall/Q-Core/pull/138))
- **Measured, not adopted: a second QR before Jacobi in the MPS SVD.** It saves
  0.2–0.5 sweeps per SVD and costs about one, so MPS runs were 4–14 % slower at
  χ ≥ 4 (`docs/benchmarks/mps-jacobi.md`).
  ([#140](https://github.com/itopall/Q-Core/issues/140),
  [#141](https://github.com/itopall/Q-Core/pull/141))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: noisy
two-qubit gates still cost one 16×16 pass each on the density matrix, which dominates
the noisy QFT (1.2–1.7× a noiseless run); under mid-circuit measurement without gate
noise, `method="auto"` still discards the MPS shots of a late bind; the estimator
measures qubit-wise commuting groups only; stabilizer sessions refuse every op that
is not Clifford, and their `probabilities` and `statevector` stop at 30 qubits like
the other engines'; observables reach any width on stabilizer and MPS sessions, the
other engines keep the 64-qubit limit; `Session.apply` maps qubits but not clbits;
noise inserts no idle errors by itself (only on explicit `id` and `delay` ops, as
Aer), has no Kraus channels on three or more qubits and no correlated readout
errors; shot sharing does not cover gate-error trajectories on the state vector and
stabilizer or MPS; the OpenQASM subset takes `pow(k) @` only for a constant integer
k and `delay` only with a literal duration, and lowers controlled gates to phases and
one-qubit gates; Qiskit 2.6 mis-exports an `mcphase` whose angle is a parameter
expression.

## [0.6.0] — 2026-12-04

Grew out of an error-correction game built on stabilizer sessions: the example
itself, and the four API gaps it hit — `Circuit.id` as the idle-noise hook, sparse
Pauli terms, a narrower circuit applied to chosen session qubits, and every shot's
bits from `run`. Like 0.5.0, it ships as prebuilt wheels and the sdist attached to the
GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** Counts per seed are unchanged for every circuit, noise model,
backend and session that worked in 0.5.0; every change adds a call or an argument.
Rust code that matches `SimError` or `IrError` exhaustively needs arms for the new
variants (`QubitMapSizeMismatch`, `DuplicateQubit`, `SparsePauliLengthMismatch`,
`DuplicatePauliQubit`).

### Added

- **Every shot's bits: `run(..., memory=True)`.** In Python it returns
  `(counts, bits)`: the usual counts, and a `(shots, num_clbits)` `uint8` NumPy array
  whose row `s` is shot `s` in draw order and whose column `i` is clbit `i` (not
  reversed as in the keys; an unwritten clbit reads 0). Works with every `method`,
  `"auto"` included. In Rust, `run_memory_on` and `run_auto_memory` return a `Memory`
  (`shot(s)`, `iter()`, `as_slice()`, `counts()`). The shots are the ones the counts
  tally, so counts per seed are unchanged with or without memory; calls without
  `memory` return the dict as before. A decoder no longer parses reversed bitstrings
  and keeps the shot order. ([#121](https://github.com/itopall/Q-Core/issues/121),
  [#122](https://github.com/itopall/Q-Core/pull/122))
- **Mapped `Session.apply`.** `Session.apply(circuit, qubits=[...])` in Python and
  `Session::apply_on(&circuit, &qubits)` in Rust apply a circuit narrower than the
  session: circuit qubit `i` acts on session qubit `qubits[i]`. A one-gate correction
  on a 49-qubit code no longer needs a 49-qubit circuit. The call is `apply` of the
  full-width circuit with every op moved, so it gives the same outcomes per seed on
  every backend, and noise rules that name qubits name session qubits. The returned
  bits are still the circuit's own clbits (no `clbits=` map: a session has no
  classical register). A map of the wrong length, a repeated qubit or one out of
  range is an error that leaves the session unchanged (new `SimError` variants
  `QubitMapSizeMismatch` and `DuplicateQubit`). Calls without `qubits` are unchanged.
  The error-correction examples use it. ([#116](https://github.com/itopall/Q-Core/issues/116),
  [#120](https://github.com/itopall/Q-Core/pull/120))
- **`Circuit.id(q)` in Python, the idle-noise hook.** The identity gate was in the IR
  and in the noise model's gate names (`"id"`) but had no Python method; the only
  idle hook was a zero-length `delay`. `Circuit.id(q)` is now exposed (and
  `Circuit::id` in Rust); a rule with `gates=["id"]` adds its errors there on every
  backend and `Session`, matching Aer, and `id` round-trips through OpenQASM. The QEC
  example uses it instead of `delay(0, q)`. ([#115](https://github.com/itopall/Q-Core/issues/115),
  [#118](https://github.com/itopall/Q-Core/pull/118))
- **Sparse Pauli terms.** Observables take `(letters, qubits, coeff)` terms next to
  dense `(label, coeff)` pairs, as Qiskit's `SparsePauliOp.from_sparse_list`: the
  `k`-th letter acts on `qubits[k]`, so `("ZZZZ", [1, 2, 4, 5], 1.0)` is a weight-4
  check without a full-width label. Python `expectation`, `estimate`,
  `Session.expectation` and the new `Session.expectation_values` (one value per term)
  take both forms, mixed; Rust adds `qcore_ir::sparse_label`,
  `PauliString::from_sparse`, `Observable::from_sparse` and
  `Session::expectation_sparse`. Stabilizer sessions take sparse terms at any width;
  the other engines keep the 64-qubit limit. Unlike Qiskit, a letter/qubit count
  mismatch and repeated, negative or out-of-range qubits are errors (new `IrError`
  variants `SparsePauliLengthMismatch` and `DuplicatePauliQubit`). The error-correction
  example drops its label helper. ([#117](https://github.com/itopall/Q-Core/issues/117),
  [#119](https://github.com/itopall/Q-Core/pull/119))
- **Error-correction example.** `bindings/python/examples/qec/qec_game.py` plays
  the repetition code and the rotated surface code (d = 3, 5, …) on a stabilizer
  `Session`: the player and a Pauli noise model flip qubits between syndrome rounds
  (ancillas reset and measured mid-circuit), exact peeks show which checks fire, a
  lookup or space-time matching decoder (plain Python) proposes the correction, and a
  peek of the logical operator shows whether it survived. A Monte Carlo mode samples
  whole memory experiments with `run(..., method="stabilizer")` and prints logical
  against physical error rates. The user guide's sessions page shows a short
  repetition-code loop (`examples/qec_repetition.py`); `tests/test_qec_game.py` is a
  one-second smoke test. No library change. ([#113](https://github.com/itopall/Q-Core/issues/113),
  [#114](https://github.com/itopall/Q-Core/pull/114))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: stabilizer
sessions refuse every op that is not Clifford, and their `probabilities` and
`statevector` stop at 30 qubits like the other engines'; sparse Pauli terms reach any
width only on the stabilizer, the other engines keep the 64-qubit observable limit;
`Session.apply` maps qubits but not clbits, and reports a clbit nothing measured into
as `False` (`run`'s memory as 0); noise inserts no idle errors by itself (only on
explicit `id` and `delay` ops, as Aer; gate durations and scheduling are not
modelled), has no Kraus channels on three or more qubits and no correlated readout
errors; shot sharing does not cover gate-error trajectories on the state vector and
stabilizer (idle relaxation on `delay` included) or MPS; the Python docstrings live
in `src/lib.rs` and the type stub, kept equal by a test rather than generated from
one source; the OpenQASM subset takes `pow(k) @` only for a constant integer k and
`delay` only with a literal duration, and lowers controlled gates to phases and
one-qubit gates, so `to_qasm3` and noise models see the lowered ops; Qiskit 2.6
mis-exports an `mcphase` whose angle is a parameter expression.

## [0.5.0] — 2026-12-04

Adds stabilizer sessions, so Clifford game loops run on up to 10 000 qubits with
every peek, a user guide whose examples are tested, and a check that the Python
docstrings match the type stub. Like 0.4.0, it ships as prebuilt wheels and the
sdist attached to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** Counts per seed are unchanged for every circuit, noise model,
backend and session that worked in 0.4.0; only stabilizer sessions are new. Python
`Session.expectation` now reports an invalid Pauli label as `invalid observable: …`.

### Added

- **Stabilizer sessions.** `Session::with_stabilizer` (Python
  `Session(n, seed, method="stabilizer", noise=None)`) drives a stabilizer tableau of
  up to 10 000 qubits, so Clifford game loops are no longer capped at state-vector
  sizes. Every peek works on it: `probability` and `expectation` are exact at any
  size, `probabilities` and `statevector` need at most 30 qubits (the global phase is
  fixed so the first nonzero amplitude is real and positive), `density_matrix` 14
  and `sample` 64. `apply` returns `NotClifford` (Python `ValueError`) for a circuit
  that is not Clifford and leaves the session unchanged; noise models with Kraus
  channels are refused (`UnsupportedNoise`); Pauli and readout noise draw like one
  `StabilizerBackend` shot. New public `StabilizerState::{probability,
  probabilities, amplitudes, sample, expectation_of, check_clifford,
  run_circuit_with_noise}`, `StabilizerBackend::DEFAULT_MAX_QUBITS`,
  `NoiseModel::has_kraus`, `Session::expectation_labels` (label-based, so
  observables on more than 64 qubits work on the stabilizer) and
  `SimError::InvalidObservable`. Python `Session.expectation` now goes through
  `expectation_labels` on every method; its invalid-label errors read
  `invalid observable: …`. Counts per seed are unchanged for every existing session
  and backend. ([#109](https://github.com/itopall/Q-Core/issues/109),
  [#110](https://github.com/itopall/Q-Core/pull/110))
- Python: a test compares every public docstring of the module (`help()`) with the
  type stub's, whitespace aside; every public method and property now has one.
  ([#106](https://github.com/itopall/Q-Core/issues/106),
  [#107](https://github.com/itopall/Q-Core/pull/107))
- **User guide.** `docs/guide/` walks a new user through installing Q-Core and
  using each feature from Python (circuits and seeds, every backend and
  `method="auto"`, exact and shot-based expectation values, noise, `Session`,
  OpenQASM 3 and Qiskit interop) and briefly from Rust, plus its limitations.
  Every code block is a copy of an example in `bindings/python/examples/` or
  `crates/{qcore-rt,qcore-qasm}/examples/`; `bindings/python/tests/test_examples.py`
  checks blocks and shown outputs against the files (`tools/sync_guide.py` rewrites
  them), and the crates' `tests/examples.rs` run the Rust examples. The README's
  long usage sections moved into the guide; CI also runs on changes to
  `docs/guide/`. ([#105](https://github.com/itopall/Q-Core/issues/105),
  [#108](https://github.com/itopall/Q-Core/pull/108))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: stabilizer
sessions refuse every op that is not Clifford, and their `probabilities` and
`statevector` stop at 30 qubits like the other engines'; MPS sessions take
observables of at most 64 qubits, labels included; noise inserts no idle errors by
itself (only on explicit `delay` ops, as Aer; gate durations and scheduling are not
modelled), has no Kraus channels on three or more qubits and no correlated readout
errors; shot sharing does not cover gate-error trajectories on the state vector and
stabilizer (idle relaxation on `delay` included) or MPS; the Python docstrings live
in `src/lib.rs` and the type stub, kept equal by a test rather than generated from
one source; the OpenQASM subset takes `pow(k) @` only for a constant integer k and
`delay` only with a literal duration, and lowers controlled gates to phases and
one-qubit gates, so `to_qasm3` and noise models see the lowered ops; Qiskit 2.6
mis-exports an `mcphase` whose angle is a parameter expression.

## [0.4.0] — 2026-12-04

Adds the `delay` op with idle (thermal-relaxation) noise matching Qiskit Aer,
OpenQASM `u1`/`u2`/`u3`, and shares work across shots for circuits with
mid-circuit measurement or reset. Like 0.3.0, it ships as prebuilt wheels and the
sdist attached to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** Counts per seed are unchanged for every circuit and noise model
that worked in 0.3.0; only models with errors on `delay` or delay relaxation are new.
A model with delay relaxation counts as a Kraus model on every circuit, so it takes
the shot-by-shot path (and the stabilizer rejects it) even for circuits without delays.
The shot sharing for mid-circuit measurement and reset gives the same bits as the
shot-by-shot path, shot by shot.

### Added

- **OpenQASM `u1`, `u2` and `u3`.** The parser takes them with Qiskit's definitions
  (`u3 = U`, `u2(φ, λ) = U(π/2, φ, λ)`, `u1 = p`, no extra global phase), also under
  `ctrl @`, `negctrl @`, `inv @`, `pow(k) @` and inside `gate` definitions; their
  controlled forms match Qiskit's `cu1`/`cu2`/`ccu3` against Aer. No IR change.
  ([#97](https://github.com/itopall/Q-Core/issues/97),
  [#99](https://github.com/itopall/Q-Core/pull/99))
- **`delay` and idle noise.** A new IR op `Op::Delay { qubit, duration }`
  (`Circuit::delay`, Python `Circuit.delay(duration, q, unit="dt")`), with durations
  in `dt`, `ns`, `us`, `ms` or `s` (an integer for `dt`, as Qiskit). Without errors a
  delay is the identity on every backend, bitwise: a circuit runs, and samples per
  seed, exactly as without its delays. Noise rules may name `delay` (one-qubit
  errors; slots and rules without names never cover it), and
  `NoiseModel::with_delay_relaxation(t1, t2, excited_state_population, qubits)` with
  `with_dt` (Python `add_delay_relaxation`, `set_dt`) adds thermal relaxation over
  each delay's duration after those errors, as Aer's `RelaxationNoisePass` (which
  `NoiseModel.from_backend` installs). A delay in `dt` under relaxation without `dt`
  is `SimError::MissingDt`. OpenQASM 3 parses `delay[<number><unit>] qubits;` (all
  qubits without operands; `duration` and `stretch` values stay unsupported) and
  `to_qasm3` writes it back. Like Aer, Q-Core inserts no idle errors by itself.
  `fixtures/aer/delay_noise.json` checks all of it against Aer.
  ([#98](https://github.com/itopall/Q-Core/issues/98),
  [#101](https://github.com/itopall/Q-Core/pull/101))

### Performance

- **Faster many-shot runs of circuits with mid-circuit measurement or reset.**
  `run_shots` keeps an outcome tree across shots: the work up to each
  measurement is simulated once per outcome path instead of once per shot, within
  a 1 GiB budget per call. It covers the state-vector and stabilizer backends
  without gate errors (readout errors are fine) and the density-matrix backend with
  any noise model. Measured 4.8–1250× on the state vector, 45–155× on the stabilizer
  and 2.6–23× on the density matrix (`docs/benchmarks/branch-sharing.md`).
  Gate-error trajectories on the state vector and stabilizer, and MPS, still run
  shot by shot. Counts per seed are bitwise unchanged.
  ([#100](https://github.com/itopall/Q-Core/issues/100),
  [#102](https://github.com/itopall/Q-Core/pull/102))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: noise
inserts no idle errors by itself (only on explicit `delay` ops, as Aer; gate
durations and scheduling are not modelled), has no Kraus channels on three or more
qubits and no correlated readout errors; shot sharing does not cover gate-error
trajectories on the state vector and stabilizer (idle relaxation on `delay`
included) or MPS; the OpenQASM subset takes `pow(k) @` only for a constant integer
k and `delay` only with a literal duration, and lowers controlled gates to phases
and one-qubit gates, so `to_qasm3` and noise models see the lowered ops; Qiskit
2.6 mis-exports an `mcphase` whose angle is a parameter expression.

## [0.3.0] — 2026-12-03

Brings the noise model to parity with Qiskit Aer (M9), parses controlled forms of
every OpenQASM gate and Qiskit's own multi-controlled exports, and speeds up noisy
density-matrix runs. Like 0.2.0, it ships as prebuilt wheels and the sdist attached
to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** Counts per seed change from 0.2.0 for some noise models (see
Changed below): models in which an op matched more than one error, Python models
that call an `add_*` twice without `gates`/`qubits`, and models with an ideal rule.
For the same circuit, noiseless runs and every other noise model keep 0.2.0's
counts on every backend; the density-matrix speed-up leaves ρ bitwise unchanged.

### Changed

- **Counts per seed change for some noise models.** Noise models match Qiskit
  Aer's (M9): errors on the same op compose in the order they were added; errors
  for an op's exact qubits replace, there, the all-gate slot and the errors without
  qubits; ideal errors added as rules are ignored. Python's `add_*` without
  `gates`/`qubits` now adds a rule, so repeated calls compose instead of replacing.
  Counts per seed change for models in which an op matched more than one error (a
  slot and a rule without qubits on the same gate, two rules without qubits, or two
  rules with the same qubits), Python models that call an `add_*` twice without
  `gates`/`qubits`, and models with an ideal rule; all other models keep their
  counts. Design in `docs/noise-parity.md`. This resolves the four noise
  differences listed under 0.2.0's known limitations; correlated (multi-qubit)
  readout errors stay out, as Aer 0.17.2 never applies them to one-qubit
  measurements.
  ([#84](https://github.com/itopall/Q-Core/issues/84),
  [#86](https://github.com/itopall/Q-Core/issues/86),
  [#90](https://github.com/itopall/Q-Core/pull/90))

### Added

- Noise (M9): rules may name `measure` (the error acts before the measurement),
  `reset` (after it) and `mcphase` (a phase on three or more qubits); Pauli channels
  take up to 8 qubits (more is a `NoiseError`); per-qubit readout errors
  (`NoiseModel::with_readout_error_on`, Python `add_readout(..., qubits=[q])`).
  `fixtures/aer/m9_noise_parity.json` checks all of them against Aer.
  ([#86](https://github.com/itopall/Q-Core/issues/86),
  [#90](https://github.com/itopall/Q-Core/pull/90))
- OpenQASM 3: `ctrl(n) @` and `negctrl(n) @` on every standard gate (`x`, `y`, `z`,
  `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `rx`, `ry`, `rz`, `p`, `U`, `swap`, and the
  controlled names below) and on defined gates; the standard gates `sx`, `U`, `cy`,
  `ch`, `crx`, `cry`, `crz`, `cu`, `ccx` and `cswap`. Qiskit's own `qasm3.dumps`
  output for multi-controlled phases (`gate mcphase…` definitions), `mcx` and other
  controlled gates now parses without rewriting. Controlled gates lower exactly to
  existing ops (no IR change), so every backend runs them; `to_qasm3` writes the
  lowered ops. ([#91](https://github.com/itopall/Q-Core/issues/91),
  [#92](https://github.com/itopall/Q-Core/pull/92))

### Performance

- DensityMatrix backend: the 16×16 kernel for two-qubit gate errors runs 8 groups
  at a time in split real/imaginary arrays, with an AVX2 build: 2.2–3.4× faster
  on its own, noisy runs 5–43 % faster (most on circuits dominated by noisy
  two-qubit gates). ρ, and so counts per seed, are bitwise unchanged
  (`docs/benchmarks/density-matrix-noise.md`).
  ([#93](https://github.com/itopall/Q-Core/issues/93),
  [#94](https://github.com/itopall/Q-Core/pull/94))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: noise has
no `delay` or idle errors, no Kraus channels on three or more qubits and no
correlated readout errors; the OpenQASM subset has no `u1`/`u2`/`u3`, takes
`pow(k) @` only for a constant integer k, and lowers controlled gates to phases
and one-qubit gates, so `to_qasm3` and noise models see the lowered ops; Qiskit
2.6 mis-exports an `mcphase` whose angle is a parameter expression.

## [0.2.0] — 2026-12-03

Adds the DensityMatrix backend (M8), an opt-in automatic backend choice, a
shot-based estimator, a richer noise model and faster stabilizer and MPS
backends. The Python distribution is now `qcore-sim` and ships as prebuilt wheels
attached to the GitHub release; nothing is published to crates.io or PyPI.

**Reproducibility.** The same seed gives the same counts as in 0.1.0 on the
state-vector and stabilizer backends and under every noise model that 0.1.0 could
build. MPS results for a seed differ from 0.1.0 by rounding, because the SVD was
rewritten twice ([#64](https://github.com/itopall/Q-Core/pull/64),
[#79](https://github.com/itopall/Q-Core/pull/79)); within 0.2.0 they do not
depend on the thread count. `method="auto"` is opt-in, so default runs keep their
backend.

### Changed

- The stabilizer backend samples terminal measurements from a measurement plan
  built once per run: each shot costs O(m·r/64) word operations instead of
  O(m·n²/64) (measured in `docs/benchmarks/stabilizer-measure-all.md`). Counts per
  seed are unchanged. ([#72](https://github.com/itopall/Q-Core/issues/72),
  [#76](https://github.com/itopall/Q-Core/pull/76))
- The Python distribution is renamed `qcore-sim` (the import name stays `qcore`)
  and carries PyPI metadata; the package uses maturin's mixed layout so wheels
  built from the sdist ship the type stubs and `py.typed`. An environment that has
  the old `qcore` distribution from a source build needs `pip uninstall qcore`
  once. ([#60](https://github.com/itopall/Q-Core/issues/60),
  [#61](https://github.com/itopall/Q-Core/pull/61))

### Added

- DensityMatrix backend (M8): exact mixed states with every gate error applied as
  a channel, no trajectories, up to 12 qubits by default and 14 at most.
  `qcore_sim::DensityMatrix` / `DensityMatrixBackend`,
  `qcore_rt::Session::with_density_matrix`, Python `method="density_matrix"` for
  `run`, `estimate` and `Session`, `density_matrix(circuit, noise=None)` and
  `Session.density_matrix()`. Matches Aer's density matrix within 1e-10
  (`fixtures/aer/m8_density_matrix.json`); `method="auto"` never picks it. Design
  in `docs/benchmarks/density-matrix-model.md`.
  ([#74](https://github.com/itopall/Q-Core/issues/74),
  [#77](https://github.com/itopall/Q-Core/pull/77),
  [#78](https://github.com/itopall/Q-Core/issues/78),
  [#80](https://github.com/itopall/Q-Core/pull/80))
- OpenQASM 3: affine angle expressions over `input` parameters (`2*theta - pi/4`,
  `a + b`) and the `negctrl @`, `inv @` and `pow(k) @` modifiers, all lowered to
  existing ops. ([#73](https://github.com/itopall/Q-Core/issues/73),
  [#75](https://github.com/itopall/Q-Core/pull/75))
- Opt-in automatic backend choice: `qcore_rt::run_auto` (Python `run_auto` and
  `run(..., method="auto")`) picks the stabilizer, state-vector or MPS backend from
  the circuit and the noise model and reports which one produced the counts.
  Thresholds measured in `docs/benchmarks/auto-backend.md` and re-measured after
  the MPS speed-up of #79 (rule unchanged); defaults are unchanged.
  ([#69](https://github.com/itopall/Q-Core/issues/69),
  [#70](https://github.com/itopall/Q-Core/pull/70);
  [#83](https://github.com/itopall/Q-Core/issues/83),
  [#87](https://github.com/itopall/Q-Core/pull/87))
- License: `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).
  ([#60](https://github.com/itopall/Q-Core/issues/60),
  [#61](https://github.com/itopall/Q-Core/pull/61))
- Noise per gate name and qubits (`NoiseModel::with_gate_error`, Python `gates=` /
  `qubits=` on every `add_*` method), two-qubit Kraus channels
  (`TwoQubitKrausChannel`, Python `add_kraus`) and thermal relaxation with an
  excited-state population (`thermal_relaxation_with_excited_population`, Python
  `excited_state_population=`). Existing models keep their counts per seed. Checked
  against Aer's density matrix (`fixtures/aer/noise_rules.json`).
  ([#66](https://github.com/itopall/Q-Core/issues/66),
  [#68](https://github.com/itopall/Q-Core/pull/68))
- Shot-based expectation values: `qcore_rt::estimate`, `estimate_with_noise` and
  `estimate_on` (Python `qcore.estimate`) measure a Pauli observable in qubit-wise
  commuting groups and return the estimate with its standard error, on any backend
  and under any noise model, reproducible per seed. Checked against exact means and
  variances from Aer's density matrix (`fixtures/aer/estimator.json`).
  ([#59](https://github.com/itopall/Q-Core/issues/59),
  [#62](https://github.com/itopall/Q-Core/pull/62))
- Release workflow: `manylinux_2_28` x86_64 wheels for CPython 3.9–3.14 and the
  sdist on every `v*` tag, attached to the GitHub release; PyPI publishing by
  manual dispatch through trusted publishing.
  ([#65](https://github.com/itopall/Q-Core/issues/65),
  [#67](https://github.com/itopall/Q-Core/pull/67))

### Performance

- MPS backend: the QR and Jacobi SVD run on split real/imaginary columns with
  fixed-order sums and an AVX2 build, and Jacobi sweeps on matrices with 128 or more
  columns run in blocks on all cores: 1.2–2.7× faster on every benchmark circuit with
  χ ≥ 9; GHZ chains are about 10 % slower (`docs/benchmarks/mps-jacobi.md`).
  MPS results for a seed differ from the previous version by rounding and do not
  depend on the thread count.
  ([#71](https://github.com/itopall/Q-Core/issues/71),
  [#79](https://github.com/itopall/Q-Core/pull/79))
- MPS backend: QR-preconditioned Jacobi SVD, gate fusion (`MpsOptions::fuse`,
  default on) and the operator path for distant diagonal gates: 1.7–4.0× faster on
  every benchmark circuit with χ ≥ 4 (`docs/benchmarks/mps-speedup.md`). MPS
  results for a seed differ from 0.1.0 by rounding.
  ([#63](https://github.com/itopall/Q-Core/issues/63),
  [#64](https://github.com/itopall/Q-Core/pull/64))

### Fixed

- `TruncationReport::fidelity_lower_bound` is now `cos²(Σ arcsin √ε)`, a true lower
  bound; `Π (1 − ε)` could exceed the fidelity after several cuts.
  ([#63](https://github.com/itopall/Q-Core/issues/63),
  [#64](https://github.com/itopall/Q-Core/pull/64))

### Documentation

- M8 milestone defined in `docs/DESIGN.md`.
  ([#57](https://github.com/itopall/Q-Core/issues/57),
  [#58](https://github.com/itopall/Q-Core/pull/58))
- M9 design record, noise-model parity with Qiskit Aer (`docs/noise-parity.md`);
  the implementation is not part of this release.
  ([#84](https://github.com/itopall/Q-Core/issues/84),
  [#85](https://github.com/itopall/Q-Core/pull/85))
- The OpenQASM limits in the `docs/DESIGN.md` follow-ups match the parser after
  #75. ([#81](https://github.com/itopall/Q-Core/issues/81),
  [#82](https://github.com/itopall/Q-Core/pull/82))

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them, the noise
model differs from Aer's in four cases, all planned for M9
([#86](https://github.com/itopall/Q-Core/issues/86)): two errors on the same gate
are not composed (Q-Core keeps the most specific, last added one), `measure` and
`reset` take no errors, readout errors are the same on every qubit, and
multi-controlled phases on three or more qubits take no gate error.

## [0.1.0] — 2026-12-02

First release. Q-Core is a classical simulator; it claims no quantum advantage.
The crates and the Python module are not published to crates.io or PyPI.

### Milestones

- **M0 — circuit IR and state vector.** `qcore-ir` circuit IR with validated ops,
  a `StateVector` backend with one- and two-qubit gates, measurement, and a
  seeded runtime (`run(circuit, shots, seed) -> Counts`). Qubit ordering is
  little-endian, as in Qiskit. ([#1](https://github.com/itopall/Q-Core/issues/1),
  [#2](https://github.com/itopall/Q-Core/pull/2))
- **M1 — reference algorithms.** Deutsch–Jozsa, Bernstein–Vazirani, QFT and
  Grover in `qcore-algo`, cross-checked against Qiskit Aer fixtures within 1e-10.
  ([#3](https://github.com/itopall/Q-Core/issues/3),
  [#4](https://github.com/itopall/Q-Core/pull/4))
- **M2 — parameters, expectation values, Python.** Parametric angles with `bind`,
  real-weighted Pauli observables with exact expectation values, QAOA MaxCut, and
  the PyO3 module `qcore` built with maturin.
  ([#7](https://github.com/itopall/Q-Core/issues/7),
  [#8](https://github.com/itopall/Q-Core/pull/8))
- **M3 — OpenQASM 3.** `qcore-qasm` parses the subset `qiskit.qasm3.dumps` emits
  for Q-Core's gate set and exports with `to_qasm3`; benchmark against Aer.
  ([#9](https://github.com/itopall/Q-Core/issues/9),
  [#10](https://github.com/itopall/Q-Core/pull/10))
- **M4 — interactive `Session`.** `apply` / `measure` / `reset` and
  non-collapsing peeks (`probabilities`, `amplitudes`, `probability`,
  `expectation`, `sample`), reproducible per seed, from Rust and Python.
  ([#35](https://github.com/itopall/Q-Core/issues/35),
  [#36](https://github.com/itopall/Q-Core/pull/36))
- **M5 — noise models.** Pauli channels after one- and two-qubit gates and readout
  errors, simulated with quantum trajectories
  ([#37](https://github.com/itopall/Q-Core/issues/37),
  [#38](https://github.com/itopall/Q-Core/pull/38)); amplitude damping, phase
  damping and thermal relaxation (T1/T2) as Kraus channels
  ([#39](https://github.com/itopall/Q-Core/issues/39),
  [#40](https://github.com/itopall/Q-Core/pull/40)). Checked against Aer's
  density matrix.
- **M6 — stabilizer backend.** Aaronson–Gottesman tableau for Clifford circuits,
  Pauli expectations matching Qiskit's `StabilizerState` exactly up to 60 qubits.
  ([#41](https://github.com/itopall/Q-Core/issues/41),
  [#42](https://github.com/itopall/Q-Core/pull/42))
- **M7 — matrix-product-state backend.** Runs any gate; truncation follows Aer's
  `matrix_product_state` rule, and every run reports its discarded weight and a
  fidelity lower bound (`run_mps`, `TruncationReport`). Design record and cost
  model ([#44](https://github.com/itopall/Q-Core/issues/44)) and implementation
  ([#51](https://github.com/itopall/Q-Core/issues/51)) landed in
  [#52](https://github.com/itopall/Q-Core/pull/52).

### Added after the milestones

- MPS sessions (`Session::with_mps`, Python `Session(n, seed, method="mps")`) and
  the MPS backend in the Python module.
  ([#53](https://github.com/itopall/Q-Core/issues/53),
  [#54](https://github.com/itopall/Q-Core/pull/54))
- Noise models in interactive sessions (`Session::with_noise`, Python
  `Session(n, seed, noise=model)`).
  ([#48](https://github.com/itopall/Q-Core/issues/48),
  [#50](https://github.com/itopall/Q-Core/pull/50))
- OpenQASM 3 `input float[64]` parameters, `gate` definitions and `ctrl @` /
  `ctrl(n) @` modifiers. ([#45](https://github.com/itopall/Q-Core/issues/45),
  [#47](https://github.com/itopall/Q-Core/pull/47))
- NumPy arrays for amplitudes, probabilities and samples, and type stubs
  (`qcore.pyi`, `py.typed`) for the Python module.
  ([#43](https://github.com/itopall/Q-Core/issues/43),
  [#46](https://github.com/itopall/Q-Core/pull/46))
- Shot sampling: a circuit whose measurements are all terminal is simulated once
  and sampled. Counts for such circuits differ from earlier builds for the same
  seed. ([#33](https://github.com/itopall/Q-Core/issues/33),
  [#34](https://github.com/itopall/Q-Core/pull/34))

### Performance

All modes give the same results on any thread count, CPU feature set, chunk size
or qubit map; `tests/kernel_equivalence.rs` checks them bitwise.

- Faster state-vector kernels, single-qubit gate fusion and `rayon` parallelism
  ([#13](https://github.com/itopall/Q-Core/issues/13),
  [#14](https://github.com/itopall/Q-Core/pull/14)).
- Two-qubit block fusion and runtime-dispatched AVX2 kernels without FMA
  ([#15](https://github.com/itopall/Q-Core/issues/15),
  [#16](https://github.com/itopall/Q-Core/pull/16)); three-qubit fusion was
  modelled and rejected ([#17](https://github.com/itopall/Q-Core/issues/17),
  [#18](https://github.com/itopall/Q-Core/pull/18)).
- Cache blocking ([#19](https://github.com/itopall/Q-Core/issues/19),
  [#20](https://github.com/itopall/Q-Core/pull/20),
  [#21](https://github.com/itopall/Q-Core/issues/21),
  [#22](https://github.com/itopall/Q-Core/pull/22)).
- Qubit remapping for cache blocking
  ([#23](https://github.com/itopall/Q-Core/issues/23),
  [#24](https://github.com/itopall/Q-Core/pull/24),
  [#25](https://github.com/itopall/Q-Core/issues/25),
  [#26](https://github.com/itopall/Q-Core/pull/26)) with batched permutation
  passes ([#27](https://github.com/itopall/Q-Core/issues/27),
  [#28](https://github.com/itopall/Q-Core/pull/28),
  [#29](https://github.com/itopall/Q-Core/issues/29),
  [#30](https://github.com/itopall/Q-Core/pull/30)); remapping threshold
  re-measured ([#31](https://github.com/itopall/Q-Core/issues/31),
  [#32](https://github.com/itopall/Q-Core/pull/32)).

### Project

- Agent instructions and milestone status
  ([#5](https://github.com/itopall/Q-Core/issues/5),
  [#6](https://github.com/itopall/Q-Core/pull/6)).
- GitHub Actions checks for the workspace and the Python bindings
  ([#11](https://github.com/itopall/Q-Core/issues/11),
  [#12](https://github.com/itopall/Q-Core/pull/12)).

### Known limitations

See "Known follow-ups" in [docs/DESIGN.md](docs/DESIGN.md). Among them: no
DensityMatrix backend, no gate fusion or automatic backend choice for MPS,
exact expectation values only (no shot-based estimator; added in 0.2.0), and an OpenQASM subset
without affine parameter expressions or `negctrl` / `inv` / `pow`.

[Unreleased]: https://github.com/itopall/Q-Core/compare/v0.25.0...HEAD
[0.25.0]: https://github.com/itopall/Q-Core/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/itopall/Q-Core/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/itopall/Q-Core/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/itopall/Q-Core/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/itopall/Q-Core/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/itopall/Q-Core/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/itopall/Q-Core/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/itopall/Q-Core/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/itopall/Q-Core/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/itopall/Q-Core/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/itopall/Q-Core/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/itopall/Q-Core/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/itopall/Q-Core/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/itopall/Q-Core/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/itopall/Q-Core/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/itopall/Q-Core/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/itopall/Q-Core/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/itopall/Q-Core/releases/tag/v0.8.0
[0.7.0]: https://github.com/itopall/Q-Core/releases/tag/v0.7.0
[0.6.0]: https://github.com/itopall/Q-Core/releases/tag/v0.6.0
[0.5.0]: https://github.com/itopall/Q-Core/releases/tag/v0.5.0
[0.4.0]: https://github.com/itopall/Q-Core/releases/tag/v0.4.0
[0.3.0]: https://github.com/itopall/Q-Core/releases/tag/v0.3.0
[0.2.0]: https://github.com/itopall/Q-Core/releases/tag/v0.2.0
[0.1.0]: https://github.com/itopall/Q-Core/releases/tag/v0.1.0
