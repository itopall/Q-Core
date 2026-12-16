# Quantum director for games (M19): design record

**Status:** implemented — proposal #271 (PR #272), design #273 (PR #274, approved by the
owner with the proposed answer to each open point at the end of this file), slices #275
(PR #276), #277 (PR #278), #279 (PR #280), #281 (PR #282), #283 (PR #284), and guide /
close-out #285. Builds on `Session` (`docs/session-state.md`), on `SeededRng` and on the
Godot extension of M18 (`docs/godot-puzzle.md`).

**Goal.** A normal game, where the player never sees a qubit, lets Q-Core run the
systems behind it: how enemies decide, how the world and its events are generated, what
loot drops, and how a run replays exactly for network sync and cheat checks. M19 adds
`qcore-director`, a game-agnostic crate for those four jobs, and exposes it to GDScript
(M19 row in `docs/DESIGN.md`, #271). The game that uses it is M20. No change to the IR,
to any backend, to `run` or to the OpenQASM 3 subset.

**What this is not.** It does not speed up or improve rendering or frame rates. And, said
plainly: at these sizes (a few qubits per decision) every distribution below could also
be produced by classical code. What the quantum model gives is one uniform description in
which events **compose** (opposite events cancel exactly, because rotations add, not
probabilities), **correlation is a tunable gate** instead of hand-written coupling, and
everything **replays bit for bit** from a seed. Anything beyond that is not claimed.

## What happens today

- `Session::new(n, seed)` runs one live state; the same seed and the same sequence of
  calls give the same outcomes. `apply`, `measure`, `reset`, `probabilities` and `sample`
  are all a game needs; a session of a few qubits is cheap (the cost per decision is measured in the slices, D7).
- `SeededRng::new(seed)` and `next_u64()` are the only source of randomness (invariant
  in `AGENTS.md`). A decision that needs its own random stream must get its seed from it.
- The IR has `ry`, `rz`, `cx`, `cz`, `h`; `qcore-algo` has `controlled` and
  `append_controlled`. There is no builder that turns a list of weights into a state.
- The Godot extension (`bindings/godot`) wraps `Session` and `qcore-game` as thin
  classes over a Godot-free `core` module that is tested without an engine; the
  director follows the same shape.

## D1. A decision is a pure function; streams are keyed

The property a game needs most: **adding an enemy, or calling the director in another
order, must not change any other enemy's decisions.**

- A decision is a pure function of `(run seed, stream key, decision counter, the events
  applied to that stream so far)`. It owns no state beyond those inputs.
- A **stream key** is a stable id the game chooses (an enemy id, `"world"`, `"loot:<room>"`).
  The stream seed is `stream_seed(run_seed, key)`, built with `SeededRng` (a seed mixed
  from the run seed and a hash of the key, then one `next_u64()` draw), so it does not
  depend on how many other streams exist or in which order they were created.
- Each decision builds a fresh `Session` from its stream seed and the decision counter,
  prepares the state, applies the events and measures. Sessions are small and short
  lived; nothing is shared between streams except the pack case in D3.
- Alternatives dropped: one global `Session` for all enemies (adding an enemy changes
  every later draw, and the register grows exponentially); a global counter for seeds
  (call order would change results).

## D2. The building block: `prepare_distribution`

Intents and loot need a state with given outcome probabilities, not a product of
independent rotations.

- `prepare_distribution(weights) -> Circuit` returns a circuit on `k = ceil(log2(len))`
  qubits (at most four, so at most sixteen outcomes) that takes `|0…0⟩` to a real-amplitude
  state whose outcome probabilities are `weights / sum(weights)` (weights non-negative, not
  all zero; padding outcomes get weight zero).
- It is built from uniformly controlled `Ry` rotations (the standard binary-tree
  decomposition into `Ry` and `CX`), using only IR gates. Tests: the probabilities equal
  the normalised weights within 1e-12 for random weight vectors, and a mutation of one
  angle makes a test fail.
- This is the one new numeric piece of M19 and the first slice, because every other part
  reads it.

## D3. Enemy intent and pack correlation

- **Intent set** (proposed, open point O3): `Patrol`, `Chase`, `Flee`, `Ambush`: four
  outcomes on two qubits.
- **Disposition.** Each enemy keeps a small classical record: base weights over the
  intents and an ordered list of **events** applied since the last decision.
- **Events** are small rotations on the intent qubits: `NoiseHeard`, `PlayerNear`,
  `Damaged`, `AllyDown`, `PlayerGone`, each with a magnitude from the game. An event is a
  fixed `Ry`/`Rz` pattern scaled by its magnitude. Because rotations compose, `PlayerNear`
  followed by `PlayerGone` of the same magnitude (the inverse rotation, with no
  non-commuting event between them) returns the intent distribution to its base
  **exactly**: an interference property that independent weighted dice would need extra
  code to imitate.
- **Decision.** `decide(enemy) -> Intent`: prepare the base distribution (D2), apply the
  events in order, measure both qubits, return the outcome and clear the events. The
  distribution before measuring is available (`intent_distribution`) for debugging and
  for a game that wants to show a "mood".
- **Packs.** Enemies in a pack (at most four, open point O4) decide on one shared
  `Session` of two qubits per member (at most eight qubits). The leader (member 0)
  decides from its own disposition and events. Each follower copies the leader's
  intent with probability `strength` and otherwise decides on its own: given the
  leader's intent `l`, follower `j` draws from `(1 − strength)·P_j + strength·[f = l]`,
  where `P_j` is its own `intent_distribution`. Strength runs from independent (0) to
  unanimous (1). The pack's stream key is the pack id.
- **As built (#307).** The first build (#277) coupled the members with a controlled
  `Ry(strength · π)` per intent bit. At strength 1 that makes a follower's bit its own
  bit XOR the leader's, so agreement peaked (three members that see the player: 0.57
  at strength 0.37) and then fell to 0.21 at 0.8. Above strength 0, each follower is now
  prepared by a two-qubit distribution preparation that is uniformly controlled by the
  leader's qubits, so its events enter through `P_j`. Strength 0 keeps the independent
  circuit op for op (`docs/DESIGN.md`, "Pack coupling").
- Alternative dropped: re-measuring the same collapsed state each tick (it would freeze
  the enemy after its first decision); a decision always starts from a fresh preparation.

## D4. World and event generation

- A `WorldSpec` is data: a list of **factors** (`storm`, `patrol_density`, `trap_rooms`,
  `richness`, …), each with a prior probability, and a list of **links**
  `(from, to, strength)` that say how one factor shifts another.
- Generation builds one `Session` with one qubit per factor (at most sixteen, open point
  O5), prepares each prior with `Ry`, applies each link as a controlled rotation in the
  listed order, then measures the factors in the **spec order**, so the measured values
  are correlated by construction and the order is fixed.
- The outcome is a `World`: the measured factor values plus the stream seed, which later
  decisions (loot, enemies) read.
- Tests: the joint distribution of a small spec matches the analytic value within 1e-12;
  a link of strength 0 gives independent factors.

## D5. Loot and chance

- A **loot table** is a list of items with weights and a **luck** value in `[-1, 1]` that
  the game computes (depth, player stats, the world's `richness`).
- `roll(table, world, luck)` prepares `prepare_distribution(weights)`, applies a rotation
  scaled by `luck` and by the world's `richness` factor toward the rare outcomes, then
  measures. Weights, luck and the world value are all inputs, so the same inputs and the
  same stream give the same item.
- Alternatives dropped: independent dice per slot (a rich world would not be reflected
  in loot unless every table coded it by hand).
- **As built (#279, PR #280):** instead of `roll_loot` taking a `World` directly, a
  realised world reaches loot through `luck_with_world(luck, world, factor, bonus)`,
  which adds `bonus` to `luck` when `factor` is active and clamps the result to
  `[-1.0, 1.0]`. That keeps `roll_loot` (and the `loot` replay-log line) independent of
  any particular world-factor name while preserving determinism.

## D6. Replay, sync and the cheat check

- Every call that changes a stream appends a line to a **log**: the stream key, the event
  or decision, and (for a decision) the result. The log header holds the run seed and the
  Q-Core version, because results are reproducible only for a given version and options
  (`AGENTS.md`).
- `replay(log)` rebuilds every decision from the run seed and the logged events and
  compares each result with the logged one. A mismatch is reported with its line number.
  That is both the network-sync check (clients agree) and the cheat check (a server
  replays a client's inputs and compares outcomes).
- **Text format.** A line-based text format written and parsed by hand: no new external
  dependency (`serde` would be one). Open point O6.
- Determinism: results do not depend on the thread count or on the order in which
  independent streams are processed (D1); a test runs the same log with the streams
  shuffled and expects equal results.

## D7. Cost

Each decision allocates a session of two to sixteen qubits and runs a handful of gates.
The design keeps it bounded: at most four qubits per intent or loot decision, eight per
pack, sixteen per world (generated once per level, not per frame).

**Measured (indicative, release build, `nproc = 20`, 2026-12-16, under heavy background
load; median of 5 runs):**

| Operation | Shape | Calls per run | Median (µs/call) |
|---|---|---:|---:|
| `Director::decide` | 1 intent (2 qubits) | 10 000 | 1.99 |
| `Director::roll_loot` | 16 items (4 qubits) | 10 000 | 11.04 |
| `Director::decide_pack` | 4 members (8 qubits) | 10 000 | 19.77 |

After the copying coupling (#307), measured interleaved with the earlier build
(release, `nproc = 20`, load about 2, 2026-12-16, median of 5 runs, 10 000 calls,
4 members, no events): `decide_pack` takes 10.5 µs at strength 0 (11.1 before, the same
circuit) and 39.8 µs at strength 0.8 (18.3 before). The follower preparation has 83 ops
for 4 members, against 44 for the rotating coupling.
| `Director::generate_world` | 16 factors, 8 links (16 qubits) | 1 000 | 2666.06 |

## D8. The GDScript surface

A `QCoreDirector` class (`RefCounted`) over a Godot-free `core` module, as in M18.
Failures return a `Dictionary` with an `error` key (or the documented empty/sentinel
value) and log via `godot_error!`; nothing panics into the engine.

**As built — `Director` (`crates/qcore-director/src/director.rs`, #281 / PR #282):**

- `Director::new(run_seed: u64) -> Self`
- `run_seed(&self) -> u64`, `log(&self) -> String`
- `disposition(&self, key: &str) -> Disposition`, `pending_events(&self, key: &str) -> &[Event]`
- `intent_distribution(&self, key: &str) -> Result<[f64; 4], DirectorError>`
- `set_disposition(&mut self, key: &str, disposition: Disposition) -> Result<(), DirectorError>`
- `push_event(&mut self, key: &str, event: Event) -> Result<(), DirectorError>`
- `decide(&mut self, key: &str) -> Result<Intent, DirectorError>`
- `decide_pack(&mut self, pack_key: &str, member_keys: &[&str], strength: f64) -> Result<Vec<Intent>, DirectorError>`
- `generate_world(&mut self, key: &str, spec: &WorldSpec) -> Result<World, DirectorError>`
- `roll_loot(&mut self, key: &str, table: &LootTable, luck: f64) -> Result<usize, DirectorError>`
- `Director::replay(text: &str) -> Result<ReplayReport, ReplayError>`
- `Director::from_log(text: &str) -> Result<(Self, ReplayReport), ReplayError>`

**As built — `QCoreDirector` (`bindings/godot/src/lib.rs`, #283 / PR #284):**

- `QCoreDirector.create(seed: int = 0) -> QCoreDirector | null`
- `run_seed() -> int`, `log() -> String`
- `set_disposition(key: String, weights: PackedFloat64Array) -> Dictionary`
- `push_event(key: String, kind: String, magnitude: float) -> Dictionary`
- `intent_distribution(key: String) -> PackedFloat64Array`
- `decide(key: String) -> String`
- `decide_pack(pack_key: String, member_keys: PackedStringArray, strength: float) -> PackedStringArray`
- `generate_world(key: String, factors: Array, links: Array) -> Dictionary`
- `roll_loot(key: String, names: PackedStringArray, weights: PackedFloat64Array, luck: float) -> Dictionary`
- `QCoreDirector.replay(text: String) -> Dictionary`

## D9. Verification

- **Analytic:** every distribution (a prepared weight vector, an intent after events, a
  pack's joint outcome, a small world's joint outcome, a loot roll) matches its closed
  form within 1e-12.
- **Determinism:** the same seed and the same event list give the same decisions
  bitwise; decisions are equal for any thread count; streams can be processed in any
  order (D1); a replayed log equals the original.
- **Cancellation:** `PlayerNear` then `PlayerGone` of equal magnitude, with no
  non-commuting event between them, leaves the intent distribution at its base within
  1e-12.
- **Mutation checks:** each of these tests fails when the relevant code is deliberately
  broken (an event angle, the stream seed derivation, the replay comparison).
- Counts per seed of existing circuits are unchanged; no new external dependency.
- The Godot side is checked with a headless script like the M18 project's.

## D10. Implementation slices

Ordered by what each slice's tests read:

1. `qcore-director`: stream seeds and `prepare_distribution`.
2. Enemy intent, events and pack correlation.
3. World spec and loot.
4. The log, `replay` and the sync and cheat check.
5. The Godot surface and a headless check.
6. The guide page and the close-out.

## Open points for the owner

Each has a proposed answer; the owner's reply (or silence on a point) fixes it.

- **O1. Stream seeds.** Proposed: `stream_seed(run_seed, key)` through `SeededRng` as in
  D1. The alternative is a plain integer hash, which would not go through `SeededRng`
  and so would need the owner's decision against the invariant.
- **O2. `prepare_distribution` size.** Proposed: at most four qubits (sixteen outcomes).
- **O3. The intent set.** Proposed: `Patrol`, `Chase`, `Flee`, `Ambush` and the five
  events of D3; the game (M20) may add more later as data.
- **O4. Pack size.** Proposed: at most four enemies per pack.
- **O5. World size.** Proposed: at most sixteen factors.
- **O6. Log format.** Proposed: a hand-written line-based text format, no new dependency.
- **O7. Crate placement.** Proposed: a new workspace crate `crates/qcore-director` with
  dependencies only on `qcore-ir`, `qcore-sim` and `qcore-rt`, like `qcore-game`.

## Findings

- **Event angle strength at magnitude 1:** because events apply `Ry` rotations to
  amplitudes rather than shifting probabilities linearly, unit magnitude is strong. On
  the default disposition (`[0.55, 0.15, 0.15, 0.15]`), a single `Damaged` event at
  magnitude `1.0` takes `P(Chase)` from `0.15` to `0.0026` (~0.003), and `PlayerGone`
  alone at magnitude `1.0` moves `P(Flee)` from `0.15` to `0.4289` (~0.43). The angle
  table in `crates/qcore-director/src/intent.rs` is data to tune against real play in
  M20.
- **Loot luck effect:** on `LootTable::sample()` (`[0.55, 0.25, 0.15, 0.05]`),
  `P(legendary)` is `0.05` at `luck = 0.0`, `0.2697` (~0.27) at `luck = 1.0`, and
  `0.00034` (~0.0003) at `luck = -1.0` (`LOOT_ANGLE = 0.6`).
