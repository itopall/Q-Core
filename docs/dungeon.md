# A dungeon game run by the quantum director (M20): design record

**Status:** implemented — proposal #287 (PR #288), design #289 (PR #290, approved by the
owner with the proposed answer to each open point at the end of this file), slices #291
(PR #299), #292 (PR #300), #293 (PR #301), #294 (PR #302), #295 (PR #303), #296 (PR #304),
play-test and tuning #297 (PR #305), and guide / close-out #298 (PR #306). Builds on the quantum director
of M19 (`docs/director.md`, `QCoreDirector`) and the Godot project layout of M18
(`docs/godot-puzzle.md`, `examples/godot-puzzle`).

**Goal.** A small, normal, playable 2D roguelike in Godot 4 where the player never sees a
qubit and the director runs the systems behind it: every enemy's intent, each floor's
conditions and every loot drop. The game is the proof that the director works in play
and the place where its untuned constants (the event angle table and `LOOT_ANGLE`,
findings of M19) meet real play (M20 row in `docs/DESIGN.md`, #287). No change to the IR,
to any backend, to `run`, to the OpenQASM 3 subset or to the director's decisions per
seed unless a later issue says so (D8).

**What this is not.** Not a release or store build, not an art project (shapes and text),
not networked (the replay log is the sync mechanism; a multiplayer layer is later), no
save games, and no claim that the quantum model speeds up or improves rendering or frame
rate. At these sizes the director's distributions could be produced classically
(`docs/director.md`, "What this is not"); M20 shows the director's description in use,
nothing more.

## What happens today

- `QCoreDirector` (`bindings/godot/src/lib.rs`) exposes `set_disposition`, `push_event`
  (`NoiseHeard`, `PlayerNear`, `Damaged`, `AllyDown`, `PlayerGone`, each with a
  magnitude), `intent_distribution`, `decide` (`"Patrol"`, `"Chase"`, `"Flee"`,
  `"Ambush"`), `decide_pack` (up to four members), `generate_world` (factors with priors
  and links, up to sixteen), `roll_loot`, `log` and `replay`.
- `replay(text)` returns `{lines, decisions}` on success and `{error, line}` on a
  mismatch, so a tampered log is already rejected at its line.
- `stream_seed(run_seed, key)` is public in `qcore-director` but not exposed to GDScript.
  The director log records director calls only; nothing in the game is random yet,
  because there is no game.
- The event table (`crates/qcore-director/src/intent.rs`, `event_pattern`) holds per-unit
  `Ry` angles on the two intent qubits; the rotation is `angle × magnitude`. At magnitude
  `1.0` a single event is strong (one `Damaged` takes `P(Chase)` from `0.15` to `0.003`).
- `examples/godot-puzzle` is the existing project shape: `project.godot`,
  `qcore.gdextension` pointing at `bindings/godot/target/`, `scenes/`, `scripts/`, and a
  headless check under `tests/`.

## D1. The game: turn-based on a grid

- **Turn-based, grid movement.** The player moves or attacks one tile per turn; then every
  enemy acts once, in a fixed order (by spawn index). Turns, not frames, are the unit of
  time.
- **Why:** it makes the whole run a pure function of the seed and the list of player
  inputs (D3). Real-time movement would tie decisions to frame timing and `delta`, so a
  replay would need a per-frame input log and would still differ across machines. Turn
  order also gives the director a natural moment to decide (D4).
- **Alternative dropped:** free real-time movement with a fixed-tick simulation. It is
  possible, but it costs a tick scheduler and per-tick input recording for no gain in what
  M20 has to show.
- **Shape of a run.** Three floors (open point O2), each a grid of about 40 × 25 tiles with
  rooms and corridors and one stairs tile. The player starts on floor 1 with 10 HP and a
  1-damage attack, and regains 3 HP (up to 10) on taking the stairs (rules 3,
  `docs/game-noise.md` slice 6). **Win:** take the stairs on floor 3. **Lose:** HP reaches 0. Each run
  starts from a seed the player can type or leave random.
- **Enemy types** (three, open point O3), each a base disposition over
  `[Patrol, Chase, Flee, Ambush]` and fixed stats:
  - **Rat** — 2 HP, 1 damage; a nuisance that flees when hurt: `[0.60, 0.20, 0.15, 0.05]`
    (tuned from `[0.50, 0.20, 0.25, 0.05]` after the play-test, D8).
  - **Guard** — 4 HP, 2 damage; spawns in packs of two or three: `[0.55, 0.25, 0.05, 0.15]`.
  - **Brute** — 5 HP, 2 damage, alone; rarely flees: `[0.40, 0.35, 0.05, 0.20]` (8 HP and
    3 damage before rules 2, `docs/game-noise.md` D6).
- **Items** (four): a potion (+4 HP), gold (score only), a shield (blocks the next hit)
  and a whetstone (+1 attack). The player picks an item up by stepping on it and uses a
  potion with a key.
- **Combat is deterministic:** an attack always hits for the attacker's damage, plus 1 for
  an enemy attacking from `Ambush`. No combat roll means no second source of randomness
  to seed and replay.
- **Art:** coloured squares and letters on a `TileMap` or plain `Control` drawing; a side
  panel shows HP, floor, items and the last few messages.

## D2. Where the rules live

- The rules are **GDScript in the example project**, split into a pure game-state layer
  and a view layer:
  - `scripts/game/` — `RefCounted` classes with no nodes: the map generator, the run state
    (floor, player, enemies, items, turn counter), the turn loop and the director glue.
    They take inputs (`move(dir)`, `attack(dir)`, `wait()`, `use_potion()`) and return
    the events of the turn.
  - `scripts/view/` and `scenes/` — draw the state, read the keyboard and call the state
    layer; they hold no rule.
- **Why:** the game is an example of how a Godot developer would use the director, so it
  should be ordinary GDScript; keeping the state layer node-free lets the headless check
  drive whole runs without a scene (as `godot-puzzle`'s check drives `QCorePuzzle`).
- **Alternative dropped:** a Rust crate `qcore-dungeon` with the rules, tested by cargo.
  It is better tested, but it turns the example into a second binding, moves the game
  away from what a game developer would write, and grows the workspace for a demo.
- **One binding addition** (open point O1): `QCoreDirector.stream_seed(key: String) -> int`,
  a read-only wrapper over the existing `qcore_director::stream_seed(run_seed, key)`. It
  writes no log line and changes no decision. The map generator seeds Godot's
  `RandomNumberGenerator` from it (D3).

## D3. Determinism of the whole run

The director already replays its own calls. A game run replays only if everything else
that shapes it is also fixed by the seed:

- **Map and spawns:** for floor `f`, a `RandomNumberGenerator` seeded with
  `stream_seed("map:f<f>")` places rooms, corridors, the stairs, enemy spawns and chest
  positions. The seed derivation goes through `SeededRng` (the project invariant); Godot's
  generator only expands it inside the game, and its output is fixed for a given Godot
  version, which the log header records alongside the Q-Core version (D6).
- **Turn order:** player first, then enemies by spawn index; the order of director calls
  inside a turn is fixed by that order. Because director streams are keyed
  (`docs/director.md` D1), the order matters only for the log text, not for any decision.
- **Inputs:** the run keeps the list of player inputs (`m:N`, `a:E`, `w`, `p`, one per
  turn). Seed plus input list rebuilds the run exactly.
- **No wall-clock or frame data** enters the state layer: no `randf()` without a seeded
  generator, no `Time`, no `delta`, no iteration over an unordered `Dictionary` where the
  order changes a result (enemies live in an `Array`).
- The headless check (D7) is what holds this: the same seed and inputs must give the same
  director log byte for byte.

## D4. What the director decides, and when

**Stream keys** (stable, chosen by the game):

| Stream | Key | Call |
|---|---|---|
| Floor conditions | `world:f<f>` | `generate_world`, once when the floor is entered |
| Map layout | `map:f<f>` | `stream_seed` only (D3) |
| A lone enemy | `f<f>:e<i>` | `set_disposition` at spawn, `push_event`, `decide` |
| A guard pack | `f<f>:pack<j>` | `decide_pack` over its members' keys |
| A chest | `loot:f<f>:c<k>` | `roll_loot` when opened |
| A kill drop | `loot:f<f>:e<i>` | `roll_loot` when the enemy dies (Brutes and guards only) |

**When an enemy decides.** At the start of its turn, if it has received an event since its
last decision or its current intent has lasted three turns (open point O4). Otherwise it
keeps acting on its current intent. Deciding every turn would make enemies jitter and fill
the log; deciding only on events would freeze an enemy that hears nothing.

**What an intent does** (one action per turn):

- **Patrol** — walk to the next of two or three waypoints in its room (chosen at spawn from
  the map generator).
- **Chase** — step along a shortest path (breadth-first search on the grid) toward the
  player; attack when adjacent.
- **Flee** — step to the neighbouring tile that most increases the path distance to the
  player.
- **Ambush** — stay still; attack with +1 damage when the player comes adjacent.

**Game events → `push_event`** (magnitudes below 1, because unit magnitude is strong; the
first tuning target, D8):

| Game event | Event | Magnitude | Pushed to |
|---|---|---|---|
| Player comes within sight (5 tiles, 3 when `dark`) | `PlayerNear` | `0.9` | that enemy |
| Player stays out of sight for three turns | `PlayerGone` | `0.9` | that enemy |
| Player attacks or opens a chest within 6 tiles | `NoiseHeard` | `0.3` | each enemy in range |
| Enemy takes damage | `Damaged` | `damage / max_hp` | that enemy |
| An ally in the same pack or room dies | `AllyDown` | `0.5` | each such enemy |

`PlayerNear` and `PlayerGone` use the same magnitude on purpose: an enemy that glimpses the
player who then stays away returns exactly to its base mood, the cancellation property of
`docs/director.md` D3, now visible in play. `PlayerGone` waits three turns out of sight
(the play-test showed that an enemy which forgot the player at once made sneaking safe,
D8); the magnitudes were `0.6` before tuning.

**Packs.** Guards of a pack decide together with `decide_pack` on their shared key, at the
turn of the pack's first member, when any member qualifies under the rule above. The pack
strength is `0.7` with or without `alarm` (tuned from `0.8` with it and `0.3` without, D8,
then 0.5, and measured under the copying coupling for rules 2, `docs/game-noise.md` D6);
the alarm makes packs bigger, not more tightly coupled. Events still
go to each member's own key.

**Floor conditions** (`generate_world` on `world:f<f>`, open point O5):

| Factor | Prior | Effect on the floor |
|---|---:|---|
| `dark` | 0.30 | sight radius 3 instead of 5, for the player and enemies |
| `alarm` | 0.25 | guards spawn as packs of three |
| `crowded` | 0.35 | two extra enemies |
| `rich` | 0.30 | one extra chest; loot luck +0.3 |
| `traps` | 0.30 | three spike tiles (1 damage when stepped on) |
| `storm` | 0.25 | every enemy decides with decoherence 0.4 (rules 2, `docs/game-noise.md` D6) |

Links: `alarm → crowded` (0.6), `dark → traps` (0.4), `rich → traps` (0.3): a floor on
alarm tends to be crowded, and a rich floor tends to be trapped. The factors are
generated before the map, so the map generator reads them.

**Loot.** Chests use `[potion 0.45, gold 0.25, shield 0.18, whetstone 0.12]`, most common
first; kill drops use the same table. Luck is `0.1 × (floor − 1)`, plus `0.3` when `rich`,
clamped to `[-1, 1]` (the rule of `luck_with_world`, written in GDScript because that
function is not exposed). `roll_loot` rotates every register qubit by
`Ry(LOOT_ANGLE × luck)`, which moves probability toward the highest indices
(`crates/qcore-director/src/loot.rs`), so the table is ordered by rarity: positive luck
favours the shield and the whetstone, the items that matter.

## D5. The screen during play

- The player sees a normal game. Optional debug overlays, off by default:
  - **F3** — each enemy's current intent as a letter above it, and on hover its
    `intent_distribution` as four bars; this is the tuning view (D8).
  - **F4** — the floor's world factors.
- No qubit, circuit or probability appears with the overlays off.

## D6. The replay log and the debug replay key

- The run keeps two things: the director log (`QCoreDirector.log()`) and the input list.
  A run file is a small text file: a header (`dungeon-run 2`, game-rules version, Godot
  version, seed), the inputs, then the director log verbatim (the log's own header
  carries the Q-Core version). Written to `user://` when
  the run ends or on demand; hand-written text, no new dependency.
- **F9 — replay check:** calls `QCoreDirector.replay(log)` on the current log and shows
  `Replay OK: N lines, M decisions` or the error and its line.
- **F10 — tamper demo:** copies the log, flips the result of one decision line (the first
  `decide` line, `Chase` ↔ `Patrol` and so on) and runs `replay` on the copy; the panel
  shows the rejection and its line, which must equal the line that was changed.
- **Full-run replay:** loading a run file re-plays the inputs from the seed in a fresh
  state and compares the rebuilt director log with the stored one. This catches changes
  outside the director (map, turn order) that `replay` alone cannot see.
- **Rules version (#310):** the second line, `rules <N>`, records
  `RunState.RULES_VERSION`. The check reads it before either replay: a file saved under
  other rules fails at line 2 with `run file was saved with rules version X, this build
  uses Y`, and a file in the earlier `dungeon-run 1` format (no rules line) fails at
  line 1 with `run file has no rules version`. Without it such a file failed with
  `an input was rejected while re-playing`, which hid the cause. **Convention:** every
  change that can make saved inputs replay differently bumps `RULES_VERSION` in the
  same PR: tuning constants (dispositions, event magnitudes, pack strengths, loot),
  the map or spawn generators, turn order, combat, or the director calls. The version
  starts at 1 with the rules after #307; pure view changes leave it alone.

## D7. Verification

- **Headless scripted run** (`tests/headless_check.gd`, as in `godot-puzzle`): drives the
  state layer with a fixed seed and a fixed input list (long enough to fight, open a
  chest and change floor), with no scene.
  - The same seed and inputs give the same director log and the same per-turn event list
    twice in one process and across two processes.
  - A different seed gives a different log.
  - `QCoreDirector.replay` passes on the log, and the full-run replay of D6 rebuilds it.
  - A tampered log (one decision changed) is rejected at the changed line.
  - Scripted runs reach a win and a loss (two input lists, two seeds).
  - The main scene loads and runs a frame without script errors.
- **Mutation checks:** the check must fail when the map seed ignores the floor, when
  enemies act in a different order within a turn, and when the tamper line check is off
  by one.
- **Binding:** the `stream_seed` wrapper gets a unit test in the Godot-free `core` module
  that it equals `qcore_director::stream_seed` for a few keys, plus the binding's existing
  clippy, fmt and test runs.
- **Human play-test:** the owner plays at least three full runs and the record gets a
  short result: what felt right or wrong, especially enemy behaviour (do they chase, flee
  and ambush when it makes sense) and loot (does a rich floor feel rich). Headless runs
  cannot check feel, pixels or input handling; a manual checklist in the project README
  covers those, as in M18.
- **Unchanged:** `cargo test --workspace`, clippy and fmt pass; counts per seed of
  existing circuits are unchanged; no new external dependency enters the workspace.

## D8. Tuning the event angles and `LOOT_ANGLE`

- An event's rotation is `table angle × magnitude`, so its **strength** is set by the
  magnitude the game passes, and the table fixes only its **direction** (how it splits
  between the two intent qubits). M20 therefore tunes magnitudes first, in the game's own
  data, which changes no director decision per seed for any other user of the crate.
- The crate's table changes only if a direction is wrong in play, for example if no
  magnitude makes `Damaged` raise `Flee` for a Brute without also killing `Ambush`. Such a
  change, or a change to `LOOT_ANGLE`, goes through its own issue, because it changes
  decisions per seed and bumps what replay compares.
- **A measured reason** means: the disposition, the events, the distribution before and
  after (from `intent_distribution`, or the loot distribution for luck), the target the
  play-test asked for, and the play-test note that motivated it. The record lists each
  change, or states that the table was kept.
- Starting targets, to be confirmed by play: a Rat that sees the player chases or flees
  with roughly equal odds; a guard that sees the player chases with `P(Chase)` above 0.5;
  a Brute at half HP still chases more often than it flees; on floor 3 of a rich floor a
  chest gives a rare item about one time in two.

### Play-test and tuning record (#297)

**Play-test.** The owner played and saved two runs. Each run file replays under the rules it
was recorded with.

- Seed 12: 116 turns, reached floor 3.
- Seed 8: won in 590 turns.
  - Took 1 damage in the whole run, and one more hit was blocked by a shield.
  - Killed no enemy: the whole run was sneaking.
  - Opened six chests: five shields and one potion.

The notes, as the saved runs and the owner's play showed them:

1. **Careful play almost never gets hurt.** An enemy forgot the player on the turn the sight
   line broke. `PlayerGone` cancelled `PlayerNear` at once and marked the enemy to decide
   again on its next turn. It then decided from its base mood: a guard has `P(Patrol)`
   0.55. Walking around a room's edge was therefore safe.
2. **Packs looked like separate enemies.** All members of a pack chose the same intent in
   31 of 63 pack decisions (seed 12) and in 150 of 262 (seed 8).
3. **Many Flee decisions came with no threat in sight.** An unseen rat flees with its base
   weight of 0.25.
4. **Five shields from six chests was chance, not a bug.** 300 seeds × 3 chests per luck
   value give these counts for potion / gold / shield / whetstone:

   | Luck | Measured (900 rolls) | Expected (`loot_distribution`) |
   |---|---|---|
   | 0.0 | 406 / 223 / 149 / 122 | 0.45 / 0.25 / 0.18 / 0.12 |
   | 0.3 | 294 / 246 / 184 / 176 | 0.343 / 0.272 / 0.199 / 0.186 |

**Changes**, all in the game's own data. Every distribution is `intent_distribution`
over `[Patrol, Chase, Flee, Ambush]`, before → after:

| Change | Measured effect | Play-test note |
|---|---|---|
| `PLAYER_NEAR_MAGNITUDE` 0.6 → 0.9 (both `PlayerNear` and `PlayerGone`) | See below. | 1 |
| `PlayerGone` is pushed after three turns out of sight (`LOSE_SIGHT_TURNS`), no longer on the first | An enemy that loses the player keeps chasing along the shortest path for three turns. The headless check pins the three turns. | 1 |
| `PACK_STRENGTH` 0.3 → 0.5; `ALARM_PACK_STRENGTH` 0.8 → 0.6, then 0.5 after the second play-test | See the agreement tables below. | 2 |
| Rat disposition `[0.50, 0.20, 0.25, 0.05]` → `[0.60, 0.20, 0.15, 0.05]` | An unseen rat flees with P 0.15 instead of 0.25. A rat that sees the player: `.28 .55 .09 .08` (old weights at 0.9) → `.33 .58 .03 .06`. | 3 |

Effect of the new magnitude:

| Case | `[Patrol, Chase, Flee, Ambush]` |
|---|---|
| Guard sees the player | `.35 .52 .00 .13` → `.24 .66 .00 .10` |
| Brute sees the player | `.21 .62 .00 .17` → `.12 .74 .00 .14` |
| Brute that sees the player, at half HP | Chase .38 → .50 against Flee .05 → .01 |

**Pack agreement.** The pack circuit's coupling is a controlled `Ry(strength × π)`. It
rotates a follower's intent bit when the leader's bit is 1; it does not copy it. At strength
1 it flips a follower whose bit is already 1 back to 0, so agreement peaks near 0.5–0.6 and
falls above that. The old alarm value of 0.8 was worse than the value without an alarm.

Two guards that both see the player, 400 seeds each:

| Strength | All agree | Agree when the leader is not on Patrol |
|---|---|---|
| 0.3 | 0.65 | 0.77 |
| 0.5 | 0.69 | 0.84 |
| 0.6 | 0.68 | 0.82 |
| 0.8 | 0.54 | 0.60 |
| 1.0 | 0.39 | 0.37 |

Three guards (an alarm pack), 400 seeds each, all three agree:

| Strength | Unseen | All three see the player |
|---|---|---|
| 0.3 | 0.33 | 0.54 |
| 0.5 | 0.46 | 0.51 |
| 0.6 | 0.48 | 0.41 |
| 0.7 | 0.50 | 0.29 |

**Targets from D8, after tuning:**

| Target | Result |
|---|---|
| A guard that sees the player chases with P(Chase) above 0.5 | Met: 0.66. |
| A Brute at half HP chases more often than it flees | Met: 0.50 against 0.01. |
| On floor 3 of a rich floor, a chest gives a rare item (shield or whetstone) about one time in two | Met: 0.44 at luck 0.5. |
| A Rat that sees the player chases or flees with roughly equal odds | Dropped. The play-test asked for enemies that press harder. Rats now chase, and `Damaged` still turns a hit rat toward Flee: `.33 .26 .29 .13` after one hit at the old magnitude. |

**Kept unchanged:** the crate's event angle table and `LOOT_ANGLE`, because every change
above was reachable through magnitudes and dispositions. Agreement in a pack stays below
about 0.85 with the current coupling. A coupling that copies the leader's intent would need
a crate change and its own issue; nothing in play has asked for one yet.

**Bots** (a check that the tuning did not break the game; bots are no model of a careful
human). 100 seeds, two bots on the shortest path to the stairs:

| Bot | Wins, before → after |
|---|---|
| Walks straight to the stairs | 11 → 7 |
| Also waits while a non-fleeing enemy is within 3 steps | 1 → 1 |

Both bots die mostly on floor 1. In the game's own decisions:

- **Pack agreement:** 0.53 → 0.61.
- **Flee share of lone decisions:** 1848 of 10201 (18%) → 1040 of 9110 (11%).

**Second play-test, with the tuned rules.** Two more runs, both of which verify:

- **Seed 12: won in 119 turns with 3 HP left.**
  - Took 7 damage in total, from a rat, a guard and two hits on floor 2.
  - Landed four hits.
- **Seed 10: lost on floor 1 at turn 160.** The floor was `alarm` + `crowded`: twelve
  enemies, three of them Brutes.
  - One Brute landed three hits for 3, 4 (from an ambush) and 3 points of damage.
  - The player hit nothing.
  - In the alarm pack, all three guards agreed in only 22 of 66 decisions.

**Change after the second play-test.** That pack figure and the three-guard table above
show that 0.6 couples a pack of three worse than 0.5 does when the guards see the player.
`ALARM_PACK_STRENGTH` therefore became 0.5. Across the 100-seed bot runs, overall pack
agreement stayed at 0.60.

These four runs meet D7's three-run play-test. Easy careful play (run 2) and hard floors
(run 4) now both occur. One more round of magnitude changes on four runs would be fitting
noise, so the remaining values stay as they are until more play.

**Follow-up.** No magnitude makes a pack of three agree more than about half the time in
sight, because the coupling rotates instead of copying. A copying coupling for
`decide_pack` belongs in its own crate issue (D8).

**Copying coupling (#307).** `decide_pack` now copies the leader's intent with probability
`strength` (`docs/DESIGN.md`, "Pack coupling"). Both pack strengths stay at 0.5. Exact
agreement at 0.5 for guards that see the player (disposition `[0.55, 0.25, 0.05, 0.15]`,
`PlayerNear` 0.9): two guards 0.68 → 0.75 and three guards 0.52 → 0.58. Agreement
now keeps rising with strength, so a higher strength is the next thing to try in play.
The agreement tables and bot figures above were measured with the rotating coupling. The
headless check's pinned md5s for the seed-42 bot run and the seed-12 winning run were
updated: the maps, the spawns, the bot outcomes and `WIN_SEED` are unchanged. Run files
saved before #307 no longer verify.

**Run files saved before this change** no longer verify: the same inputs now meet different
enemies, and the replay rejects the first input that no longer applies.

**Rules 2 (M26, #416).** The storm factor, pack strength 0.7 and the Brute at 5 HP and
2 damage; measured reasons and bot figures are in the delivery record of
`docs/game-noise.md`.

**Rules 3 (M26 play-test, #421).** The play-test results of rules 2 and the stairs heal
(+3 HP on taking the stairs, up to 10) are in the delivery record of
`docs/game-noise.md`, slice 6.

## D9. Implementation slices

Ordered by what each slice's checks read:

1. `QCoreDirector.stream_seed` in the binding, with its `core` test (if O1 is accepted).
2. `examples/dungeon`: project skeleton, the state layer's map generator and run state,
   one floor, the player moving and attacking; headless check for map determinism.
3. Enemies and the director glue: dispositions, events, decisions, intents, packs; the
   turn loop; headless determinism checks for decisions.
4. Floors, world conditions, items and loot, win and lose; headless win and loss runs.
5. The view: the scene, keyboard input, the side panel, the F3/F4 overlays.
6. The run file, F9/F10 and the full-run replay; the tamper checks.
7. Play-test and tuning: the play-test result, any magnitude changes with their reasons,
   and (only if needed) a separate issue for the crate's table.
8. Guide page and close-out.

## Open points for the owner

Each has a proposed answer; the owner's reply (or silence on a point) fixes it.

- **O1. Map randomness.** Proposed: add the read-only `QCoreDirector.stream_seed(key)`
  and seed Godot's `RandomNumberGenerator` from it. Alternatives: build the map from
  director calls (`roll_loot` used as a dice; awkward and fills the log), or a separate
  seed for the map (two seeds per run; the map would no longer follow from the run seed).
- **O2. Floors.** Proposed: three floors of about 40 × 25 tiles.
- **O3. Enemy types.** Proposed: Rat, Guard (packs) and Brute with the dispositions in D1.
- **O4. Decision rule.** Proposed: decide on a new event or after three turns on the same
  intent.
- **O5. World factors.** Proposed: `dark`, `alarm`, `crowded`, `rich`, `traps` with the
  priors and links in D4.
- **O6. Project name and place.** Proposed: `examples/dungeon`, next to
  `examples/godot-puzzle`, sharing the same `qcore.gdextension` layout.
- **O7. Tuning scope.** Proposed: tune magnitudes in the game first; change the crate's
  event table or `LOOT_ANGLE` only through a separate issue with measured reasons (D8).
