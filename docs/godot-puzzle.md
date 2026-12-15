# Godot binding and circuit puzzle (M18): design record

**Status:** approved by the owner (#261) with the proposed answer to each open point (end of this
file). Proposal #259 (PR #260), design #261. All slices are in: `qcore-game` (#263), the extension (#265), the Godot project (#267) and the guide and close-out (#269). Builds on `Session`, which
exists for games (`docs/DESIGN.md`, fixed decisions; shared classical state in
`docs/session-state.md`), and on the Python binding as the precedent for a binding with
its own manifest.

**Goal.** Q-Core gets its first game consumer: a Godot extension that exposes a
`Session` to GDScript, and one playable circuit puzzle on top of it (M18 row in
`docs/DESIGN.md`, #259). The player places gates on a few qubits to reach a target
outcome distribution and sees the measured result. No change to the IR, to any
backend, to `run` or to the OpenQASM 3 subset.

**What this is not.** A claim about frame rates, rendering or any speed-up of a game.
The simulator costs CPU time per call; the puzzle uses at most four qubits, where a
call takes microseconds. Noise mechanics, multiplayer, replay tooling, Unity, a C ABI
and WASM stay out (M18 "stay out" list).

## What happens today

- `qcore_rt::Session` already offers what a puzzle needs: `new(num_qubits, seed)`,
  `apply(&Circuit)` and `apply_on`, `measure`, `reset`, `probabilities()` (indexed with
  qubit `q` as bit `q`), `probability(qubit)`, `amplitudes()` and `sample(shots)`.
  `probabilities()` is exact on the state vector and does not collapse the state.
- The IR builds the gates a puzzle needs: `h`, `x`, `z`, `s`, `t`, `ry`, `rz`, `cx`,
  `cz`, `swap`. `Circuit::push` validates every op and returns an error instead of
  panicking.
- `bindings/python` is a standalone crate (`[workspace]` in its own manifest, `cdylib`,
  path dependencies on the five library crates) that wraps `Session` as `PySession`.
  The Godot binding follows the same shape.
- No game-engine binding exists and no Godot editor is installed on the development
  machine, so nothing here has been run in Godot yet.

## D1. The dependency: `godot` (gdext)

The binding depends on the `godot` crate (godot-rust, "gdext"), version 0.5.6 at the
time of writing (crates.io, updated 2026-11-22).

- **Where it lives.** Only in `bindings/godot/Cargo.toml`, which carries its own
  `[workspace]` table like the Python binding. The root workspace, `Cargo.lock` of the
  workspace and every library crate gain no dependency. `bindings/godot/Cargo.lock` is
  committed, as `bindings/python/Cargo.lock` is.
- **Toolchain.** The crate needs Rust 1.94 or newer; the repository builds with 1.100.1
  today. The manifest records `rust-version = "1.94"` for the binding only.
- **License.** The crate is MPL-2.0, the repository is MIT OR Apache-2.0. MPL-2.0 is
  file-level copyleft: using the crate as an unmodified dependency does not extend it
  to Q-Core's own files, and a built extension that statically links it carries the
  MPL notice for the crate's files. This is an open point for the owner (O2) because it
  is the first non-MIT/Apache dependency in the repository; the binding's README will
  state it.
- **Alternatives dropped.** A C ABI over `Session` loaded through GDScript's
  `GDExtension` C interface by hand: more unsafe code in this repository for no gain
  over a maintained binding crate. A Python bridge process: adds an interpreter to a
  game for four-qubit work.

## D2. Where the puzzle logic lives

The binding is thin; the puzzle rules are plain Rust with no Godot types.

- **New crate `crates/qcore-game`** (workspace member, dependencies only on
  `qcore-ir`, `qcore-sim` and `qcore-rt`; no external dependency). It holds `Gate`,
  `Board` (slots of placed gates per qubit column), `Level`, the level list and
  `evaluate`. `cargo test --workspace` covers it, so the rules and the win check are
  tested in the same run as the rest and without a Godot editor.
- **`bindings/godot`** only converts Godot types (`Variant`, `PackedFloat64Array`,
  `Dictionary`) to and from `qcore-game` and `qcore-rt` calls.
- **Alternative dropped:** the logic inside the binding crate. It would leave the rules
  untested by `cargo test --workspace`, and the owner's verification line (`cargo test
  --workspace`) would say nothing about the puzzle.
- The new member changes the workspace's member list, which is the one structural edit
  to the root manifest; it is an open point (O1) because the alternative above avoids it.

## D3. The gate set and the board

- **Gates:** `H`, `X`, `Z`, `S`, `T`, `CX` and `CZ`. `ry` and `rz` stay out of the
  first puzzle (continuous angles need a different input control); `swap` is not
  needed by the levels. The set is closed under what the three first levels use and
  can grow without changing the API (gates are named by a string id).
- **Board:** `n` qubits (1 to 4) and `m` columns. A slot holds one single-qubit gate or
  one end of a two-qubit gate. A column applies its gates left to right in qubit order;
  a two-qubit gate occupies two slots in its column. The board builds a `Circuit`
  column by column with the IR builders, so `Circuit::push` validates every op and a bad
  placement returns an error to GDScript instead of panicking.
- **Qubit order:** qubit `q` is bit `q` of an outcome index, as everywhere in Q-Core.
  The puzzle displays outcomes as bitstrings with the highest qubit first (the `Counts`
  convention), and the example's README repeats this once for players.

## D4. Levels and the win check

A level has `n`, `m`, a gate budget, a list of allowed gates and a target distribution
over the `2^n` outcomes.

- **Win check on exact probabilities, not on sampled counts.** `evaluate` runs the
  board on a fresh `Session`, takes `probabilities()` and compares with the target. The
  level is solved when the largest absolute difference over outcomes is at most a
  per-level tolerance (default `1e-6`). Sampling would make a correct board fail by
  chance and a wrong one pass; exact probabilities make the check deterministic.
- **The measure button is flavour, not judgement.** "Measure" runs `Session::measure`
  on the placed circuit with the player's seed and shows one outcome; it never decides
  a win.
- **First levels** (tested analytically in `qcore-game`):
  1. *Flip* — 1 qubit, allowed `X`; target `|1⟩` with probability 1.
  2. *Coin* — 1 qubit, allowed `H`; target 50/50.
  3. *Bell* — 2 qubits, allowed `H`, `CX`; target `00` and `11` at 1/2 each.
  4. *Interference* — 1 qubit, allowed `H`, `Z`; target `|1⟩`: `H Z H` is the solution,
     and `H H` is the trap that shows interference.
  More levels are data, not code.
- **A solution check.** Every shipped level carries a reference solution that the tests
  place and evaluate, so a level that cannot be solved fails `cargo test`.

## D5. The GDScript surface

Two `RefCounted` classes, registered with gdext (`#[derive(GodotClass)]`,
`#[godot_api]`, `#[func]`):

- **`QCoreSession`** — a thin `Session` wrapper: `create(num_qubits, seed)` (a static
  constructor returning `null` and printing the error on failure), `apply_gate(name,
  qubits)`, `measure(qubit) -> bool`, `reset(qubit)`, `probabilities() ->
  PackedFloat64Array`, `probability(qubit) -> float`, `amplitudes() ->
  PackedFloat64Array` (re, im pairs). Errors come back as a `Dictionary` with an
  `error` key or as the documented empty value; no method panics into the engine.
- **`QCorePuzzle`** — the game: `level_count()`, `load_level(index)`,
  `level_info() -> Dictionary` (qubits, columns, allowed gates, target, budget),
  `place(column, qubit, gate_name, partner_qubit)`, `clear(column, qubit)`,
  `evaluate() -> Dictionary` (`probabilities`, `distance`, `solved`), `measure(seed)
  -> int`.

Both are `RefCounted`, so GDScript frees them; no raw pointer or manual free crosses the
boundary.

## D6. Determinism

- The seed is a `u64` the caller passes; the same seed, the same placed circuit and the
  same Q-Core version give the same measured outcome, on the same rules as `Counts`
  (invariants in `AGENTS.md`). GDScript integers are 64-bit signed; the binding
  documents that seeds are taken as their bit pattern.
- Results through the binding equal the Rust API **bit for bit** for the same seed:
  the parity tests compare the binding's wrapper functions with direct `Session` calls.

## D7. Verification

What a Godot editor is not needed for:

- `qcore-game` tests: the analytic distributions of the four levels, the reference
  solutions, the error cases (a gate on a missing qubit, a two-qubit gate with equal
  qubits, a gate not allowed in the level), and a mutation check — each of these tests
  fails when the win comparison or the column order is deliberately broken.
- The binding's non-Godot functions: parity against `Session`, run with `cargo test
  --manifest-path bindings/godot/Cargo.toml` and checked with `clippy -D warnings` and
  `fmt --check`, as the Python binding is.

What stays manual: loading the extension in the Godot editor and playing the levels.
`examples/godot-puzzle/README.md` lists the steps and the expected outcome of each
level. **Godot is not installed on the development machine**, so the first play-test is
a step for the owner (open point O3).

No workflow change: the CI triggers, `paths` and `timeout-minutes` change only with the
owner's approval. A CI job for the binding would spend Actions minutes and needs a
Godot-free build only; it is left out of M18 and listed as a follow-up.

## D8. Implementation slices

Ordered by what each slice's tests read (the workflow rule in `AGENTS.md`):

1. `qcore-game`: `Gate`, `Board`, `Level`, `evaluate`, the four levels and their tests
   (depends on nothing new).
2. `bindings/godot`: the crate, `QCoreSession`, `QCorePuzzle`, parity tests, README and
   license note (depends on 1 and on the owner's answer to O1 to O3).
3. `examples/godot-puzzle/`: the Godot project, scenes and scripts for the four levels,
   the manual checklist (depends on 2).
4. Guide page and close-out in `docs/DESIGN.md` and the CHANGELOG.

## Open points for the owner

Each has a proposed answer; the owner's reply (or silence on a point) fixes it.

- **O1. Where the puzzle logic lives.** Proposed: a new workspace crate
  `crates/qcore-game`, so `cargo test --workspace` covers it (D2). The alternative keeps
  it inside `bindings/godot` and leaves the root workspace untouched.
- **O2. The MPL-2.0 dependency.** Proposed: accept `godot` 0.5.x as a dependency of the
  binding only (D1), with the license noted in the binding's README. The alternative is
  to drop the Godot binding and ship the puzzle as a Python game.
- **O3. Godot version and the first play-test.** Proposed: target the Godot 4 stable
  release the owner installs (the `.gdextension` file sets `compatibility_minimum`
  accordingly); the owner installs Godot and runs the manual checklist. Downloading
  Godot is a step the assistant takes only on an explicit yes.
- **O4. The gate set and levels.** Proposed: the seven gates and four levels of D3 and
  D4; more levels later are data.
- **O5. CI for the binding.** Proposed: none in M18 (D7).
