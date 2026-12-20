# Noise in the games, a puzzle campaign and a dungeon rebalance (M26): design record

**Status:** delivered — proposal #382 (PR #384), design #387 (PR #388, approved by the
owner with the proposed answer to each open point at the end of this file), delivered in
#399, #404, #411, #418, #422 and #424 (see "Delivery record"). The puzzle window's human
play, one of the exit criteria, is not met (slice 6). Builds on the circuit puzzle of
M18 (`docs/godot-puzzle.md`, `qcore-game`, `examples/godot-puzzle`), the quantum director
of M19 (`docs/director.md`, `qcore-director`) and the dungeon of M20 (`docs/dungeon.md`,
`examples/dungeon`).

**Goal.** Noise becomes a mechanic in both games. The circuit puzzle grows from four
levels into a short campaign whose last chapter has noisy levels: every gate costs
fidelity, so a circuit that is right without noise can lose. The director gains an
optional decoherence strength on intent decisions, which the dungeon drives from a new
world condition. The dungeon gets the rebalance its play-tests asked for (pack strength
under the copying coupling of #307, the Brute fight at attack 1). The puzzle window gets
its first human play, unplayed since M18.

**What this is not.** No change to the IR, to any backend, to `run`, to the OpenQASM 3
subset or to counts per seed of existing circuits. No new external dependency. Not a
C ABI or Unity binding (the next game-track milestone), not WebAssembly, not a CI job for
the Godot binding (needs the owner's approval and unblocked Actions billing), not a
binary replay log, not a separate RNG and replay library, not a Wave Function Collapse
generator. No real art or sound, no release build, no macOS or Windows testing, and no
rendering or frame-rate claim. At these sizes every distribution here could be computed
classically; the games show Q-Core's description in use, nothing more.

## What happens today

- `qcore_game::levels()` returns four levels (`flip`, `coin`, `bell`, `interference`).
  `Level` is a struct with public fields (`id`, `name`, `num_qubits`, `num_columns`,
  `gate_budget`, `allowed_gates`, `target`, `tolerance`, `solution`). `evaluate` runs the
  board on `Session::new(n, 0)` and compares `probabilities()` with the target by the
  largest absolute difference against `tolerance` (default `1e-6`). The gate set is `H`,
  `X`, `Z`, `S`, `T`, `CX`, `CZ`.
- `QCorePuzzle` (`bindings/godot`, `PuzzleCore` in `core.rs`) exposes `level_count`,
  `load_level(index)`, `level_info`, `place`, `clear`, `evaluate` and `measure(seed)`;
  `measure` runs the board on `Session::new(n, seed)` and measures qubits `0..n`.
- `decide_intent` builds `intent_circuit(disposition, events)` on `Session::new(2, seed)`
  with `seed = stream_seed(run_seed, "<key>#<counter>")` and measures qubit 0 then
  qubit 1. `decide_pack` builds `pack_circuit` (copying coupling since #307) and measures
  qubits in ascending order. `Director` keeps a per-key disposition, pending events and
  counter; its log (format version 1) has `disposition`, `event`, `decide`, `pack`,
  `world` and `loot` lines.
- The dungeon (`examples/dungeon/scripts/game/run_state.gd`) has five world factors
  (`dark`, `alarm`, `crowded`, `rich`, `traps`), `PACK_STRENGTH` and
  `ALARM_PACK_STRENGTH` 0.5, `PLAYER_ATTACK` 1 and `PLAYER_MAX_HP` 10, and
  `RULES_VERSION` 1. Enemy kinds (`enemy.gd`): rat 2 HP / 1 damage, guard 4 / 2, brute
  8 / 3. Combat has no hit chance: a hit always lands; an ambush adds 1 damage; a
  whetstone adds 1 attack; a shield blocks one hit.

## D1. The campaign

The four existing levels keep their ids, their index in `levels()`, their data and their
results. New levels are appended, so a level index saved by a game stays valid. Every
level is data with a reference solution (D4 of M18).

| # | Id | Chapter | Qubits | Allowed | Target | Reference solution |
|---|---|---|---|---|---|---|
| 0 | `flip` | Basics | 1 | X | `\|1⟩` | X |
| 1 | `coin` | Basics | 1 | H | 50/50 | H |
| 2 | `bell` | Entanglement | 2 | H, CX | `00`, `11` at 1/2 | H, CX |
| 3 | `interference` | Interference | 1 | H, Z | `\|1⟩` | H, Z, H |
| 4 | `two-coins` | Basics | 2 | H | uniform over 4 | H on both |
| 5 | `anti-bell` | Entanglement | 2 | H, X, CX | `01`, `10` at 1/2 | H, CX, X on qubit 1 |
| 6 | `ghz` | Entanglement | 3 | H, CX | `000`, `111` at 1/2 | H, CX(0,1), CX(1,2) |
| 7 | `half-turns` | Interference | 1 | H, S | `\|1⟩` | H, S, S, H (`S² = Z`) |
| 8 | `eighth-turns` | Interference | 1 | H, T | `\|1⟩` | H, T, T, T, T, H (`T⁴ = Z`) |
| 9 | `kickback` | Interference | 2 | X, H, CX | `11` | X on 1, H on both, CX(0,1), H on both |
| 10 | `fragile-bell` | Noise | 2 | H, X, Z, CX | `00`, `11` at 1/2 | H, CX |
| 11 | `fragile-ghz` | Noise | 3 | H, X, CX, CZ | `000`, `111` at 1/2 | H, CX(0,1), CX(1,2) |

- **Chapters** are a separate list, `qcore_game::chapters()`, returning each chapter's
  name and its level ids in play order (Basics: 0, 1, 4; Entanglement: 2, 5, 6;
  Interference: 3, 7, 8, 9; Noise: 10, 11). The level index stays the identity, so the
  existing order is untouched and no field is added for the chapter.
- **Budgets and columns** are set per level so the reference solution fits with room for
  a wrong attempt (for example `eighth-turns`: 6 columns, budget 6; `kickback`: 4
  columns, budget 6). On noisy levels the budget is deliberately larger than the
  reference needs, so a longer circuit can be built and lose (D3).
- **No new gates** (open point 4): rotation gates need an angle control in the window;
  the four chapters are expressible with today's set, and `S²` and `T⁴` teach phase in
  steps. Rotation gates stay a later choice.

## D2. The level noise spec

- `Level` gains `noise: Option<LevelNoise>`, with
  `LevelNoise { one_qubit: f64, two_qubit: f64 }`: the depolarizing probability applied
  after every one-qubit and every two-qubit gate. `None` is a noiseless level, as
  today. Both probabilities lie in `[0, 1]` and are checked by `evaluate`
  (`InvalidLevel` otherwise).
- The spec becomes a `NoiseModel` with `with_one_qubit_error(PauliChannel::depolarizing(1, p1))`
  and `with_two_qubit_error(PauliChannel::depolarizing(2, p2))`; no other channel enters.
- **Channels (open point 1):** depolarizing per gate only. It makes the cost of a gate
  the whole mechanic, which a player can read from the board. Amplitude damping per idle
  column would make column layout matter and needs idle ops (`delay`) the board does not
  have; readout error changes sampled bits, not the probabilities the win check reads.
  Both stay out.
- Adding a public field breaks code that builds `Level` with a struct literal. In the
  workspace `level.rs` and three tests in `tests/puzzle.rs` do (they gain `noise: None`),
  and `qcore-game` is pre-1.0; the change is recorded in `CHANGELOG.md`. A constructor is not added: levels are data in `levels()`.

## D3. The noisy win check

- `evaluate` on a level with `noise: Some(..)` runs the board on
  `Session::with_density_matrix(n, 0, SimOptions::default(), Some(model))` and reads
  `probabilities()`. The density matrix applies each error as a channel (M8): no draws,
  so the check stays a deterministic check on exact probabilities, as M18 decided.
  Noiseless levels keep `Session::new(n, 0)`, so their `Evaluation` is unchanged bit for
  bit. Four qubits is at most a 256-entry ρ; cost is negligible.
- **Win rule (open point 2):** the same rule as every level, the largest absolute
  difference against the noiseless target, at most `tolerance`. A noisy level sets its
  `tolerance` between the reference solution's difference and the difference of the
  best wrong-but-ideal circuit within the budget (for example H, CX, Z, Z on
  `fragile-bell`, or a GHZ built with H, CZ and extra H on `fragile-ghz`). One rule keeps
  the window and the check simple; a fidelity threshold would add a second number the
  player must learn. The tests pin both sides (D7).
- `Evaluation` gains no field: the window shows `max_diff` against `tolerance` as it
  does today, and the noise indicator (D4) says why the bars no longer reach the target.
- **The measure button** on a noisy level runs the board on the same density-matrix
  session with the player's seed and measures qubits `0..n` in order. A noisy session's
  measurement goes through `run`; it draws from the session's `SeededRng`, so the same
  seed gives the same outcome. It stays flavour, never judgement.

## D4. The puzzle window

- `QCorePuzzle` gains `chapters()` (an array of `{name, levels}`) and `level_info` gains
  `chapter` and `noise` (`{}` for a noiseless level, `{one_qubit, two_qubit}`
  otherwise). Nothing existing changes name or meaning.
- The window gets a level select grouped by chapter (a list or a menu; no new asset) and,
  on noisy levels, a line that names the error per gate and a fidelity hint next to the
  bars. Placeholder style as in M18.
- The headless check (`examples/godot-puzzle/tests`) loads every level through the
  binding, places its reference solution and expects `solved`; on each noisy level it
  places the pinned losing circuit and expects not solved; it checks that `measure` with
  one seed gives the same outcome twice on a noisy level.

## D5. Decoherence in the director

- **The model.** The intent register passes through a two-qubit depolarizing channel of
  strength `d ∈ [0, 1]` before it is measured: `ρ → (1 − d)ρ + d·I/4`. Its measured
  distribution is `Q = (1 − d)·P + d/4`, where `P` is today's `intent_distribution`. At
  `d = 1` an enemy's intent ignores its disposition and events.
- **How a decision draws (open point 3).** For `d > 0`, `decide_intent` computes `P` from
  `intent_circuit` exactly (state vector), mixes it into `Q`, prepares `Q` with
  `prepare_distribution` on `Session::new(2, seed)` and measures qubit 0 then qubit 1.
  That is the same seed and the same two draws as a noiseless decision; only the
  prepared state differs. The measurement statistics equal those of the channel applied
  to ρ, without a density-matrix session or a dummy gate to hang a `NoiseModel` error on
  (a model attaches errors to gates, and its per-gate composition would make `d` mean
  something different for every disposition). **For `d = 0` the code takes today's path
  unchanged**, so every decision per seed is bitwise the same as before; `d = 0` is the
  default.
- **Packs.** `decide_pack` applies each member's own `d` to that member's `P_j` before the
  coupling, so the leader draws from its `Q_leader` and a follower from
  `(1 − s)·Q_j + s·[f = l]`. When every member has `d = 0` the pack takes today's
  circuit op for op. When any member has `d > 0` every member is prepared from its
  distribution: the leader with `prepare_distribution(Q_leader)`, a follower with the
  leader-controlled preparation of #307 over `Q_j` (at strength 0, with
  `prepare_distribution(Q_j)`). That needs an internal `pack_circuit` variant that takes
  distributions; the public signature stays.
- **API.** `Director::set_decoherence(key, d)` (persistent per key, like the
  disposition; `InvalidDecoherence` outside `[0, 1]` or not finite) and
  `Director::decoherence(key)`. `intent_distribution(key)` returns `Q`, the distribution
  the decision actually draws from. GDScript: `QCoreDirector.set_decoherence(key, d)`
  returning the usual `{}` / `{error}` dictionary.
- **Log.** A new body line `decoherence <key> <d>`, written by `set_decoherence` and read
  by `replay`. The format header stays `qcore-director-log 1`: every existing log still
  parses and replays, and a log with the new line is refused by an older build at that
  line, which the version line already warns about. The regrouping rule of `log.rs`
  carries over: a `decoherence` line belongs to its key's stream, and a `pack` line also
  depends on its members' `decoherence` lines.

## D6. The dungeon

- **Storm.** A sixth world factor, `storm` (prior 0.25, no link), appended after
  `traps`. On a storm floor the game calls `set_decoherence(key, STORM_DECOHERENCE)` for
  every enemy when it spawns, with `STORM_DECOHERENCE = 0.4` as the starting value; the
  side panel names the condition. Enemies on a storm floor act less on what they see:
  a guard that sees the player chases with `0.6·0.66 + 0.1 = 0.50` instead of 0.66.
  Adding a factor changes the world circuit, so floors per seed may change.
- **Pack strength.** Exact agreement from `pack_distribution` under the copying coupling
  is measured for strengths 0.5 to 1.0 in steps of 0.1, for two and three guards that
  see the player and that do not (the tables of `docs/dungeon.md` D8, redone). The
  starting value is the lowest strength where three guards in sight agree at least 0.7,
  then play decides; `ALARM_PACK_STRENGTH` follows the same table.
- **The Brute (open point 5).** With no hit chance a duel is arithmetic. At attack 1 the
  player needs 8 hits on a Brute; the Brute kills a 10-HP player in 4 hits (3 damage).
  The proposed fix is in the enemy's data, not in the player's growth or the loot:
  Brute 5 HP and 2 damage. Striking first, the player then wins a straight duel at full
  health with 2 HP left (5 hits against 4 hits of 2). An ambushing Brute strikes first
  and adds 1, so it deals 3 + 4 × 2 = 11 before its fifth hit taken: an ambushed player
  at full health loses unless a shield blocks a hit or a potion is drunk. A Brute stays
  the most dangerous enemy and is still not worth fighting hurt; a hit Brute may also
  flee (`Damaged`), which the scripted duel pins.
  Changing player growth would change every fight, and loot is already tuned to the
  rare-item target of D8.
- **Rules version.** All three changes land in one slice with `RULES_VERSION` 1 → 2, as
  the convention of `docs/dungeon.md` D6 requires; the headless check's pinned digests
  are re-pinned in that slice with the reason.
- **Measured reasons.** Each changed constant gets, in the delivery record: the
  distribution or agreement before and after, the scripted duel or bot figures before
  and after (the two bots of D8, 100 seeds), and the play-test note that motivated it.

## D7. Verification

- **Puzzle rules (`qcore-game`).**
  - Every level's reference solution evaluates `solved`; the four existing levels give
    the same `Evaluation` bit for bit as before (pinned values).
  - Noiseless target probabilities match analytic values within 1e-12.
  - Noisy probabilities match an independent reference within 1e-12: a dense
    `Σ K ρ K†` evaluation written in the test (no shared code with the backend), and a
    closed form for `fragile-bell`.
  - On each noisy level the reference solution wins and the pinned ideal-but-longer
    circuit loses, and both stay correct without noise (so the loss is noise).
  - Evaluation is identical across runs and thread counts; `LevelNoise` outside `[0, 1]`
    is `InvalidLevel`; `chapters()` lists every level exactly once.
- **Director.**
  - `decide`, `decide_pack` and `intent_distribution` at `d = 0` give the same results
    per seed as before on the existing test seeds (pinned).
  - At `d ∈ {0.25, 0.5, 1}`: `intent_distribution` equals `(1 − d)·P + d/4` within
    1e-12, and `pack_distribution` equals its analytic value within 1e-12.
  - Decisions are identical on every thread count; a log with `decoherence` lines
    replays; a tampered `decoherence` value or decision is rejected at its line;
    regrouping by key keeps a log valid.
- **Dungeon.** The headless check passes on rules version 2: same seed and inputs give
  the same director log twice and across processes, a storm floor appears for a pinned
  seed, a scripted Brute duel at attack 1 ends as D6 computes, and a run file saved
  under rules 1 fails at line 2 with the rules message.
- **Mutation checks.** The checks must fail when the noisy evaluation uses the state
  vector, when the noisy level's tolerance admits the losing circuit, when `d` is
  applied as `d/4` only (no `(1 − d)` factor), when `d = 0` takes the new path, and when
  the `decoherence` log line is skipped by `replay`.
- **Human play-test.** The owner plays every puzzle chapter and at least three dungeon
  runs on rules 2, including one storm floor. The record states what felt right or
  wrong: puzzle difficulty and whether the noise chapter reads, enemy behaviour in a
  storm, pack fights and the Brute. Headless runs cannot check feel, pixels or input;
  the projects' README checklists cover those.
- **Unchanged.** `cargo test --workspace`, clippy and fmt pass, and the binding's own
  clippy, fmt and tests; counts per seed of existing circuits are unchanged; no new
  external dependency enters the workspace or the binding's manifest. The Python binding
  exposes neither crate and is untouched.

## D8. Implementation slices

Ordered by what each slice's checks read:

1. `qcore-game`: `LevelNoise`, the density-matrix win check, the eight new levels and
   `chapters()`, with the rule tests.
2. Puzzle binding and window: `chapters()`, the `level_info` fields, noisy `measure`,
   level select and noise line; the headless check.
3. `qcore-director`: `set_decoherence`, the mixed decision and pack paths, the log line
   and replay; the director tests.
4. `QCoreDirector.set_decoherence` and its `core` test.
5. Dungeon rules 2: `storm`, measured pack strength, the Brute data; headless check and
   re-pinned digests; measured reasons in the record.
6. Play-test: the puzzle and dungeon results, and at most one round of changes from
   them with their reasons (a further rules bump if inputs replay differently).
7. Guide pages (`docs/guide/godot.md`, `director.md`, `dungeon.md`) and close-out.

## Open points for the owner

Each has a proposed answer; the owner's reply (or silence on a point) fixes it.

- **O1. Noise channels.** Proposed: depolarizing after every gate only (D2).
- **O2. Noisy win rule.** Proposed: the existing largest-difference rule with a per-level
  tolerance between the reference solution and the best losing circuit (D3).
- **O3. Decoherence mechanism.** Proposed: mix the exact distribution, prepare it and
  measure with the same seed and draws; `d = 0` keeps today's path; packs apply each
  member's `d` to its own distribution (D5).
- **O4. Rotation gates.** Proposed: none in M26 (D1).
- **O5. The Brute fix.** Proposed: Brute 5 HP and 2 damage (D6).
- **O6. Storm.** Proposed: a sixth world factor, prior 0.25, decoherence 0.4 for every
  enemy on the floor (D6).
- **O7. Record placement.** Proposed: this file, `docs/game-noise.md`; the dungeon's
  play-test results go in its delivery record here, with a pointer from
  `docs/dungeon.md`.

## Delivery record

| Slice | Issue / PR | What landed |
|---|---|---|
| — | #382 / #384, #387 / #388 | The proposal, then this record with the owner's answers. |
| 1 | #390 / #399 | `LevelNoise`, the density-matrix win check, the eight new levels and `chapters()` in `qcore-game` (D1–D3), with the rule tests. |
| 2 | #403 / #404 | `Level::session(seed)`, `QCorePuzzle.chapters()`, the `level_info` keys `chapter` and `noise`, noisy `measure`; the window's level list by chapter, noise line and fidelity floor; the headless check (D4). |
| 3–4 | #407, #408 / #411 | `Director::set_decoherence`, the mixed decision and pack paths, the `decoherence` log line and replay (D5); `QCoreDirector.set_decoherence` and `decoherence`. |
| 5 | #416 / #418 | Dungeon rules 2: `storm`, both pack strengths 0.7, the Brute at 5 HP / 2 damage, re-pinned headless check (D6; record below). |
| 6 | #421 / #422 | The play-test and rules 3, the stairs heal (record below). |
| 7 | #424 | The guide pages (`docs/guide/godot.md`, `director.md`, `dungeon.md`, the guide index and the README layout table) and this close-out. The minor release follows separately. |

### Close-out (#424)

Where the delivery departs from or adds to D1–D7:

- **Noisy tolerances (D2, D3).** Both noisy levels put 10% depolarizing after every
  one- and two-qubit gate. `fragile-bell`: reference solution 0.025 from the target,
  tolerance 0.045, the losing H, CX, Z, Z 0.06775. `fragile-ghz`: 0.06, 0.08 and 0.098475
  for a GHZ whose first CX is built from H, CZ, H (#399).
- **A shared session builder (D3, D4).** `Level::session(seed)` builds the level's
  state-vector or density-matrix session, so `evaluate` (with seed 0) and the binding's
  `measure` cannot drift apart; noiseless levels still run on `Session::new(n, 0)` bit
  for bit (#404).
- **The window (D4).** `chapters()` returns each chapter's level indices beside its ids,
  so the window needs no lookup. The "fidelity hint" is a floor, the product of `1 − p`
  over the placed gates, not an estimate. The board's slots shrink on the 7-column,
  3-qubit level so it fits the 1000×640 window (#404).
- **Director API (D5).** Beyond the design, free functions with a `_with_decoherence`
  suffix for intent circuits, distributions and decisions, alone and in packs, and a
  `DecoherenceLengthMismatch` error when the free pack functions get fewer or more
  strengths than dispositions. `rayon`, already in the workspace, enters
  `qcore-director` as a dev-dependency only, for the thread-count test (#411).
- **Both pack strengths (D6).** D6 named `ALARM_PACK_STRENGTH`; `PACK_STRENGTH` followed
  the same row (0.7), so bigger alarm packs are not also tighter ones (#418).
- **The seed-42 digest (D7).** The headless check's director digest leaves out the log's
  `version` line, which records the Q-Core version and had made the old pin stale on
  `main` (#418).
- **Rules 3 (D8, slice 6).** The play-test's one round of changes was the stairs heal,
  `RULES_VERSION` 2 → 3 (#422).
- **Human play (D7).** The dungeon was played on rules 2, including the storm floor of
  seed 2 (one run saved, others played but not saved), and again on rules 3. The puzzle
  window was not played: the owner skipped it as a game nobody would play, so the
  exit criterion "human play of the puzzle window" is not met and whether the Noise
  chapter reads to a player is unchecked; the headless check (89 PASS) is the only
  evidence for the window.
- **Mutation checks (D7).** Each listed mutation failed a check and was reverted: noisy
  levels on the state vector and a tolerance that admits the loser (#399); `measure` on
  the state vector and `level_info` without `noise` (#404); `d/4` without the `(1 − d)`
  factor, `d = 0` on the new path for singles and packs, `replay` skipping the
  `decoherence` line, followers ignoring their `d` (#411); no `set_decoherence` call, the
  rules-1 Brute, `PACK_STRENGTH` 0.5 (#418); `STAIRS_HEAL = 0` (#422).
- **Unchanged.** No change to the IR, a backend, `run`, the OpenQASM 3 subset or counts
  per seed of existing circuits; no new external dependency in the workspace or the
  binding's manifest; the Python binding is untouched.

### Slice 5: dungeon rules 2 (#416)

`RULES_VERSION` 1 → 2 in `examples/dungeon`: the `storm` factor, both pack strengths
and the Brute's data change together, so a run file saved under rules 1 is rejected at
line 2 with the rules message (the headless check covers it). Nothing in a crate or the
binding changes. Every figure below was measured on this branch; the scratch programs
that produced them are not committed.

**Pack strength.** Exact agreement (all members on the same intent) from
`pack_distribution` under the copying coupling, guard disposition
`[0.55, 0.25, 0.05, 0.15]`, "in sight" meaning one `PlayerNear` at 0.9 for every member:

| Strength | Two, unseen | Two, in sight | Three, unseen | Three, in sight | Three in sight, storm (d = 0.4) |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.695 | 0.751 | 0.491 | 0.576 | 0.456 |
| 0.6 | 0.756 | 0.801 | 0.577 | 0.649 | 0.546 |
| **0.7** | 0.817 | 0.851 | 0.670 | **0.728** | 0.646 |
| 0.8 | 0.878 | 0.900 | 0.772 | 0.813 | 0.755 |
| 0.9 | 0.939 | 0.950 | 0.882 | 0.903 | 0.873 |
| 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The lowest strength at which three guards in sight agree at least 0.7 is 0.7 (0.728), so
`ALARM_PACK_STRENGTH` (packs of three) 0.5 → 0.7. `PACK_STRENGTH` (packs of two) follows
the same row, 0.5 → 0.7: two guards in sight then agree 0.851 instead of 0.751, and a
single value keeps the alarm's meaning of "bigger packs, not tighter ones"
(`docs/dungeon.md` D4). Play-test note: in the second play-test the three guards of an
alarm pack agreed in only 22 of 66 decisions, and packs looked like separate enemies
(`docs/dungeon.md` D8, note 2). In the bot runs below, all members agree in 0.66 of
pack decisions before and 0.78 after.

**Storm.** Intent distributions `[Patrol, Chase, Flee, Ambush]` without and with
decoherence 0.4 (`(1 − d)·P + d/4`):

| Enemy | Without storm | Storm |
|---|---|---|
| Rat, unseen | `.600 .200 .150 .050` | `.460 .220 .190 .130` |
| Rat, sees the player | `.326 .583 .033 .058` | `.296 .450 .120 .135` |
| Guard, unseen | `.550 .250 .050 .150` | `.430 .250 .130 .190` |
| Guard, sees the player | `.237 .660 .001 .103` | `.242 .496 .100 .162` |
| Brute, unseen | `.400 .350 .050 .200` | `.340 .310 .130 .220` |
| Brute, sees the player | `.121 .742 .001 .136` | `.173 .545 .100 .182` |

A guard in sight chases with 0.496, the 0.50 of D6. The headless check pins seed 2
floor 1 as a storm floor (ten enemies, ten `decoherence … 0.4` lines, the log replays).
Of the floors the stairs bot reached over 100 seeds, 48 of 204 were stormy (prior 0.25).
`STORM_DECOHERENCE` stays at D6's starting value 0.4; no play-test has seen a storm yet
(slice 6).

**The Brute** 8 HP / 3 damage → 5 HP / 2 damage, at attack 1 and 10 HP, by direct combat
calls (the headless check runs the rules-2 column):

| Duel | Rules 1 (8 HP, 3 damage) | Rules 2 (5 HP, 2 damage) |
|---|---|---|
| Player strikes first | lost after landing 4 of 8 hits | **won with 2 HP** after 5 hits |
| Brute ambushes (first hit +1) | lost after landing 2 hits | lost after landing 4 hits |
| Ambush, one shield | lost after landing 4 hits | won with 2 HP |

The director-driven duel on seed 42 (the player attacks when adjacent, else steps
closer) is pinned: the Brute chases and hits for 2, ambushes for 3, flees after the third
hit it takes, comes back, ambushes for 3 again and dies to the fifth hit; the player ends
with 2 HP. A Brute that sees the player still chases more often than it flees at half
HP: after two hits (`Damaged` 1/5 each) `.180 .552 .008 .261`, after three
`.201 .452 .024 .323` (rules 1, four hits of 1/8: `.191 .502 .015 .292`). Play-test note:
in the second play-test (seed 10) one Brute landed hits for 3, 4 and 3 while the player
hit nothing (`docs/dungeon.md` D8).

**Bots.** 100 seeds (1–100), the two bots of `docs/dungeon.md` D8 rebuilt on the
current state layer: *stairs* is the headless check's `_stairs_bot_run` (shortest path to
the stairs, moves into an enemy in its way, drinks a potion at 4 HP or less); *cautious*
also waits, up to five turns in a row, while a non-fleeing enemy is within 3 steps. At
most 600 turns; no run hit the limit. All three changes together, rules 1 → rules 2:

| Figure | Stairs bot | Cautious bot |
|---|---|---|
| Wins | 11 → 20 | 1 → 0 |
| Deaths on floor 1 / 2 / 3 | 41 / 35 / 13 → 30 / 36 / 14 | 81 / 16 / 2 → 81 / 15 / 4 |
| Killed by a Brute / guard / rat / trap | 53 / 29 / 6 / 1 → 36 / 34 / 9 / 1 | 37 / 51 / 10 / 1 → 35 / 49 / 16 / 0 |
| Pack decisions where all agree | 3042 / 4579 (0.66) → 4043 / 5160 (0.78) | 2214 / 3324 (0.67) → 2550 / 3265 (0.78) |
| Flee share of lone decisions | 0.12 → 0.13 | 0.11 → 0.13 |
| Mean turns | 64.3 → 73.8 | 47.9 → 48.6 |

Brutes go from the first to the second cause of the stairs bot's deaths, packs press
together, and the cautious bot still dies on floor 1, since waiting next to a chasing
enemy is the wrong play; bots are no model of a careful human. The small rise in lone
Flee decisions is the storm's `d/4` share.

**Headless check** (`examples/dungeon/tests/headless_check.gd`), re-pinned for rules 2:

- Seed-42 bot run: event md5 `0fc7d6d7…` → `521b27b9…`; director md5 `61393d59…` →
  `b03d3497…`, now without the log's `version` header line. The old pin had gone stale on
  `main` because that line records the Q-Core version (0.17.0) and the pin was taken
  under 0.14.0; the event md5 still matched. Leaving the line out keeps the pin on the
  log's content.
- Seed-12 winning run: `ef79612f…` → `341ca41d…` (still a win, 116 turns, 4 HP left).
- New: a storm floor (seed 2 floor 1), each enemy's decoherence on every floor of seeds
  1–30, the storm guard's `P(Chase)` ≈ 0.50, the arithmetic Brute duels, the pinned
  director-driven duel, and the storm line in the side panel.
- Mutation checks: dropping the `set_decoherence` call, restoring the rules-1 Brute and
  restoring `PACK_STRENGTH` 0.5 each fail the check (4, 4 and 2 failures).

### Slice 6: play-test (#421)

**What was played.** The owner played the dungeon on rules 2 from a fresh debug and
release build of the binding (both headless checks green: puzzle 89 PASS, dungeon 55
PASS). The saved run is seed 2 (storm on floor 1; floor 2 dark with traps; floor 3
alarm, crowded, traps): won on floor 3 after 564 turns with 3 HP left, attack still 1,
four potions and one shield unused. Other runs were played but not saved.

**The puzzle was not played.** The owner skipped it as a game nobody would play, so D7's
"every puzzle chapter" is not met and the noise chapter's readability stays unchecked
by a person; the headless check is the only evidence for the puzzle window.

**Notes.**

- The dungeon is more playable than before rules 2.
- Finishing a run gets much harder floor by floor (the owner first said "as the seed
  grows" and confirmed floors). Bot figures agree, and show the seed number itself has
  no effect: over seeds 1–200 the stairs bot wins 9, 11, 8 and 10 runs in each block of
  50 seeds, and arrives on floor 2 with 6.4 HP and on floor 3 with 5.2 HP on average,
  with attack 1 throughout. Nothing restores HP between floors except a potion.
- The owner did not notice that P drinks a potion; the four unused potions of the seed-2
  run are that note. Not changed in this slice (the key is listed in the README and the
  side panel counts potions); a candidate for the guide or a later UI pass.
- Storm, packs and the Brute drew no specific complaint.

**Change: a stairs heal (rules 3).** Taking the stairs to the next floor heals
`STAIRS_HEAL = 3` HP, up to the maximum of 10, and logs `heal:<hp>` when the HP rises;
the side panel says "You catch your breath". Agreed with the owner over the
alternatives of more whetstones (would break the rare-item target of `docs/dungeon.md`
D8) and no change. Player growth, enemies and loot are untouched. `RULES_VERSION` 2 → 3,
so run files saved under rules 2 (the owner's seed-2 run included) are rejected at line 2.

Bot figures, seeds 1–200, at most 600 turns (no run hit the limit), rules 2 → rules 3:

| Figure | Stairs bot | Cautious bot |
|---|---|---|
| Wins | 38 → 56 | 1 → 1 |
| Wins per block of 50 seeds | 9 / 11 / 8 / 10 → 16 / 15 / 12 / 13 | 0 / 0 / 1 / 0 → 0 / 0 / 1 / 0 |
| Deaths on floor 1 / 2 / 3 | 59 / 72 / 31 → 59 / 56 / 29 | 157 / 36 / 6 → 157 / 35 / 7 |
| Killed by a guard / Brute / rat / trap | 80 / 65 / 16 / 1 → 69 / 62 / 13 / 0 | 98 / 75 / 26 / 0 → 98 / 76 / 25 / 0 |
| Mean HP on arriving at floor 2 | 6.40 → 8.48 | 6.23 → 8.26 |
| Mean HP on arriving at floor 3 | 5.22 (69 runs) → 8.33 (85 runs) | 5.29 (7) → 8.12 (8) |

Floor 1 is unchanged by construction; the heal turns floor-2 and floor-3 deaths into
wins. The owner's seed-2 inputs replayed under rules 3 still win, with 9 HP instead of 3.

**Second play, rules 3.** The owner played again on rules 3 and found the game better
balanced. That run was not saved.

**Headless check**, rules 3: 56 PASS. Re-pinned: the seed-12 winning run `341ca41d…` →
`26043d89…` (still a win in 116 turns, 9 HP left instead of 4), because of the new
`heal` events and the HP carried down. The seed-42 bot run and the Brute duel never take
the stairs and keep their pins. New: entering floor 2 at 5, 9 and 10 HP gives 8, 10 and
10 HP, with a `heal` event only in the first two. Mutation check: `STAIRS_HEAL = 0`
fails the new check and the seed-12 pin.
