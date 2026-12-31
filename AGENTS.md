# Q-Core agent instructions

Q-Core is a general-purpose quantum core in Rust: a small, stable kernel
(circuit IR + execution + results) with pluggable simulation backends, serving
algorithms, simulations and games. It is a classical simulator and claims no
quantum advantage.

## Read first

- `docs/DESIGN.md` — fixed decisions, milestones and their status, known
  follow-ups. It is the single source of project state; do not add a separate
  status file.
- `README.md` — layout, build, fixture regeneration.

## Layout

| Path | Role |
|---|---|
| `crates/qcore-ir` | Circuit IR — the contract every frontend compiles to; `Angle`, `Observable`, classical `Var` / `Expr` / `Store` |
| `crates/qcore-sim` | `Backend` trait, `StateVector`, `StabilizerState`, `MpsState`, `DensityMatrix`, gate matrices, `SeededRng`, expectation, `pauli_prop` (expectation values of wide circuits by Pauli propagation), `NoiseModel` |
| `crates/qcore-rt` | `run` / `run_on` → `Counts`; `run_memory_on` → `Memory` (per-shot bits); `run_mps` (counts + truncation report); `expectation`; gradients; `optimize` (`Optimizer`: gradient descent, Adam, L-BFGS, SPSA); `Session` (apply / measure / peek, shared classical state) |
| `crates/qcore-algo` | Reference algorithms; `tests/aer_*.rs` cross-check Aer |
| `crates/qcore-qasm` | OpenQASM 3 subset `parse` / `to_qasm3`; `tests/qiskit_exports.rs` parses real Qiskit output |
| `crates/qcore-game` | Circuit-puzzle rules for games: `Gate`, `Board`, `Level`, `evaluate` (exact-probability win check), twelve built-in levels in four chapters, two of them noisy |
| `crates/qcore-director` | Quantum director for games: keyed seed streams, `prepare_distribution`, enemy intent and packs, world model and loot, the `Director` with a replay log, and `register`: odds, links and waves of a game's session, shared by the Godot, C and WebAssembly bindings |
| `bindings/python` | PyO3 module `qcore` (own manifest, outside the workspace) |
| `bindings/godot` | Godot 4 extension (gdext; own manifest, outside the workspace): Godot-free `core` over `Session`, `qcore-game` and `qcore-director`, plus the `QCoreSession`, `QCorePuzzle` and `QCoreDirector` classes |
| `bindings/c` | C ABI (own manifest, outside the workspace): shared library `qcore_c` and the generated `include/qcore.h` over `Session` and `Director`; `unsafe` only in `raw` and the exported functions |
| `bindings/wasm` | WebAssembly module (wasm-bindgen; own manifest, outside the workspace): JavaScript classes over `Session` and `Director`; every argument is checked in `input`; no `unsafe` |
| `bindings/godot-web` | WebAssembly build of `bindings/godot` for Godot web exports (own manifest, pinned nightly and gdext commit); no code of its own. `tools/export_dungeon_web.py` exports `examples/dungeon` with it and writes the release archive |
| `examples/c-director` | C program over `qcore.h`, run by `bindings/c/tests/c_program.rs` and shown in `docs/guide/c.md`; its output is in `director.expected.txt` |
| `bindings/wasm/examples` | JavaScript examples, run by `bindings/wasm/tests/node.rs` and shown in `docs/guide/web.md`; their output is in the `.expected.txt` files |
| `bindings/godot/addon` | Readme and `.gdextension` file of the release archive `qcore-godot-<version>.zip`; `tools/build_godot_android.py` builds the Android libraries, `tools/package_godot_addon.py` packs it with the guide's Godot pages and `tools/check_godot_addon.py` loads it in Godot |
| `tools/gen_aer_fixtures.py` | Writes `fixtures/aer/*.json` from Qiskit Aer |

## Invariants — do not change without an explicit decision in `docs/DESIGN.md`

- Qubit `q` is bit `q` of a basis-state index (little-endian, Qiskit ordering).
- Gate matrices and angles follow Qiskit conventions (`Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})`).
- `Counts` bitstrings put the highest clbit first.
- All randomness goes through `qcore_sim::SeededRng`; the same seed must give the
  same counts for a given Q-Core version and `SimOptions`. Do not swap the generator.
- Simulation results must not depend on the thread count, CPU features, cache-block
  size or qubit remapping: parallel kernels are element-wise, reductions stay
  sequential, SIMD builds never use FMA, blocked and remapped runs apply the same
  kernels in the same order per amplitude and restore the qubit order before any
  measurement, reset or reduction (`tests/kernel_equivalence.rs` checks all of them
  bitwise).
- `Circuit::push` validates every op; library code returns errors instead of
  panicking. `expect` only where the value is provably valid, with the reason.

## Workflow

- Default branch: `main`. Never commit or push to it directly.
- One GitHub issue per piece of work (label `enhancement`, `bug` or
  `documentation`), one branch per issue: `<type>/<issue>-<slug>`, created from
  an up-to-date `origin/main` with `--no-track`.
- When a milestone splits into several PRs, order them by what each one's tests
  read: Aer fixtures hold circuits as Qiskit's QASM text, so a test that reads one
  lands with or after the parser support it needs.
- Changes land through a draft PR that references the issue (`Closes #N`) and
  states what ran locally and what did not. The human owner approves every merge;
  merges are squash merges.
- Commit messages, code comments and docs are in English.

## Verification before any commit

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

When `bindings/python` or anything it exposes changes — behaviour included, such as
what `parse` / `to_qasm3` accept or write, since the guide's Python examples run them —
also run (setup in `README.md`):

```bash
PYO3_PYTHON=$PWD/.venv-fixtures/bin/python cargo clippy --manifest-path bindings/python/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/python/Cargo.toml --check
.venv-fixtures/bin/python -I -m unittest discover -s bindings/python/tests -v   # after maturin develop
```

When `bindings/c` or anything it exposes changes, also run (setup in
`bindings/c/README.md`):

```bash
cargo test --manifest-path bindings/c/Cargo.toml
cargo clippy --manifest-path bindings/c/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/c/Cargo.toml --check
(cd bindings/c && cbindgen --config cbindgen.toml --crate qcore-c --lockfile Cargo.lock --output include/qcore.h --verify)
```

When `bindings/wasm` or anything it exposes changes, also run (setup in
`bindings/wasm/README.md`):

```bash
cargo test --manifest-path bindings/wasm/Cargo.toml
cargo clippy --manifest-path bindings/wasm/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/wasm/Cargo.toml --check
```

When `bindings/godot`, the crates it exposes or its two example projects change, also run
(the headless checks need Godot 4.8; steps in each project's `README.md`):

```bash
cargo test --manifest-path bindings/godot/Cargo.toml
cargo clippy --manifest-path bindings/godot/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/godot/Cargo.toml --check
```

When `bindings/godot-web`, `bindings/godot` or `examples/dungeon` changes, also export the
dungeon and play a turn in a browser (setup in `bindings/godot-web/README.md`):

```bash
python3 tools/export_dungeon_web.py --godot <Godot 4.8 binary>
```

## CI and Actions minutes

`.github/workflows/ci.yml` runs the same checks (jobs `rust`, `python`, `c`,
`wasm`, `godot` and `godot-windows`) on non-draft pull requests that touch code, examples, fixtures, tools, the user
guide or the workflow. The
repository is private, so every run spends the account's Actions minutes: each job is
rounded up to a whole minute, about 23 Linux and 3 Windows minutes for a full run (the
v0.23.0 release PR), and it takes about 12–23 minutes to finish:

- Before marking a code PR ready or releasing, tell the owner the expected minutes. A
  job that fails within seconds without starting points to billing, not to the code:
  read the run's annotations and report it instead of rerunning. Only the owner decides
  to change the repository's visibility.
- Run the checks above locally first; CI confirms, it does not debug.
- Keep PRs as drafts while working (drafts skip CI) and push once; mark the PR
  ready when local verification passes.
- Rerun a failed job only after a fix, or once for a documented flaky failure.
- Triggers, `paths`, `concurrency` and `timeout-minutes` change only with the
  owner's approval. Actions stay pinned to commit SHAs and
  downloaded tools (`cbindgen`, `wasm-bindgen`, Godot) to SHA-256 sums.

Report both the local runs and the CI result in the PR.

## Testing conventions

- Compare amplitudes with explicit tolerances (`1e-12` for analytic values,
  `1e-10` against Aer fixtures).
- New algorithms get analytic tests and, where Qiskit has an independent
  implementation, an Aer fixture. Never hand-edit fixture JSON: change
  `tools/gen_aer_fixtures.py` and regenerate (see `README.md`).
- The Qiskit environment lives in `.venv-fixtures/` (git-ignored); versions are
  pinned in `tools/requirements-fixtures.txt`.
- When adding a check that should catch a bug, confirm it fails on a deliberate
  mutation before trusting it.
