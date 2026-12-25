# Q-Core dungeon (Godot 4 example)

A small turn-based roguelike in which the quantum director
([`QCoreDirector`](../../bindings/godot)) runs the systems behind the game. The
player never sees a qubit. Design: [`docs/dungeon.md`](../../docs/dungeon.md)
(M20).

> **Status: done (M20).** The game plays from floor 1 to a win or a loss.
> Every enemy intent, each floor's conditions and every loot drop come from the
> director. A run is saved as a text file that replays and rejects tampering.
> The magnitudes, dispositions and pack strengths below were tuned by play
> (record in `docs/dungeon.md` D8); rules 2 (M26) add the `storm` factor and
> set the pack strength and the Brute from measurements
> (`docs/game-noise.md`, delivery record); rules 3 add the stairs heal after the
> M26 play-test. Guide page:
> [A dungeon run by the director](../../docs/guide/dungeon.md).

## Prerequisites and build

1. Build the GDExtension library from the repository root (Rust 1.94 or newer).
   The Godot editor binary loads the **debug** library and an export loads the
   release one, so build both if you use both:

   ```bash
   cargo build --manifest-path bindings/godot/Cargo.toml
   cargo build --release --manifest-path bindings/godot/Cargo.toml
   ```

   `qcore.gdextension` points straight at `bindings/godot/target/{debug,release}/`,
   so nothing needs to be copied.

2. Open `examples/dungeon/project.godot` in **Godot 4.8** (or later) and run the
   main scene (`scenes/main.tscn`).

To play it in a browser instead, export it with `tools/export_dungeon_web.py`; the setup is in
[`bindings/godot-web`](../../bindings/godot-web/README.md). Runs are then saved in the
browser's own storage.

## How to play

- Arrows or WASD move one tile. Each key press is one turn.
- Hold **Shift** with a direction to attack that tile.
- **Space** waits a turn.
- Moving into an enemy attacks it.
- Enemies are coloured squares: rats (brown, 2 HP), guards in pairs (red, 4 HP)
  and brutes (purple, 5 HP). When your HP reaches 0 the run is lost; press
  **Enter** for a new run.
- The yellow tile is the stairs to the next floor. Taking the stairs heals 3 HP, up
  to 10. **Taking the stairs on floor 3 wins the run.**
- Brown boxes are chests: step on one to open it. Coloured dots are items, which
  you pick up by stepping on them. Guards and brutes drop one item when they
  die.
  - **potion** (red): press **P** to drink one for +4 HP.
  - **gold** (yellow): score only.
  - **shield** (grey): blocks the next hit.
  - **whetstone** (green): +1 attack.
- Grey crosses are spike traps. They deal 1 damage when you step on them.
- The new-run screen takes a seed (a whole number) to replay a run; empty picks
  one from the clock. The side panel shows the seed, HP, attack, potions,
  shields, gold, the turn and the last messages.
- **F3** shows each enemy's current intent as a letter above it (P, C, F, A).
  Hovering an enemy shows its exact intent distribution right now, from
  `QCoreDirector.intent_distribution`. **F4** lists the floor's world factors.
  Both are off by default; with them off, no qubit or probability appears.

## What the director decides

- **Every enemy's intent** is one of Patrol, Chase, Flee or Ambush. A lone
  enemy uses `decide` on its key `f<floor>:e<i>`. A guard pair uses
  `decide_pack` on `f<floor>:pack<j>` with strength 0.7, and the first living
  member decides for both.
- An enemy decides again when it has received an event since its last decision,
  or after three turns on the same intent.
- Game events go to the director through `push_event`:

  | Event in the game | Director event | Magnitude |
  |---|---|---|
  | the player comes into sight (5 tiles, clear line) | `PlayerNear` | 0.9 |
  | the player stays out of sight for three turns | `PlayerGone` | 0.9 |
  | the player attacks within 6 tiles | `NoiseHeard` | 0.3 |
  | the enemy is hit | `Damaged` | damage / max HP |
  | a pack mate or room mate dies | `AllyDown` | 0.5 |

- Each intent maps to one action: **Patrol** walks between two waypoints in the
  room, **Chase** walks to the player and attacks when adjacent, **Flee** steps
  away, and **Ambush** stays put and hits for +1 when the player comes adjacent.
- **Each floor's conditions** come from `generate_world` on `world:f<floor>`
  before the map is built:

  | Factor | Prior | Effect |
  |---|---:|---|
  | `dark` | 0.30 | sight radius 3 instead of 5 |
  | `alarm` | 0.25 | guards come in packs of three |
  | `crowded` | 0.35 | two extra enemies |
  | `rich` | 0.30 | one extra chest (3 instead of 2), and loot luck +0.3 |
  | `traps` | 0.30 | three spike tiles |
  | `storm` | 0.25 | every enemy decides with decoherence 0.4 (`set_decoherence`); the side panel says so |

  Links: `alarm → crowded` (0.6), `dark → traps` (0.4), `rich → traps` (0.3).
- **Loot.** Chests and kill drops use `roll_loot` on `loot:f<floor>:c<k>` and
  `loot:f<floor>:e<i>` with the table `[potion 0.45, gold 0.25, shield 0.18,
  whetstone 0.12]`. Luck is `0.1 × (floor − 1)`, plus 0.3 on a rich floor. Luck
  moves probability toward the rarer end of the table. Opening a chest is loud,
  like an attack.
- Combat has no roll. The only randomness is the director and the seeded map
  and spawn generators (`stream_seed("map:f<f>")` and `stream_seed("spawn:f<f>")`).

## Run file, replay and the cheat check

A run is saved as a text file in `user://runs/` when it ends (on Enter) or on
**F8**. The format is hand-written and adds no dependency:

```text
dungeon-run 2
rules <game-rules version>
godot <Godot version>
seed <run seed>
inputs m:N m:E a:S w p ...
director
<the QCoreDirector log, verbatim>
```

- **F9** checks the current run in two ways. First, `QCoreDirector.replay`
  rebuilds every director decision from the seed and the logged events. Then
  the full-run replay re-plays the inputs from the seed and compares the rebuilt
  director log line by line, which also catches changes outside the director
  (map, spawns, turn order). It shows `Replay OK: N lines, M decisions, T turns`
  or the rejection and its run-file line.
- **F10** is the tamper demo. It flips the first `decide` result in a copy of
  the run file and checks the copy. The panel shows the changed line and the
  line where the check rejects it, and the two must be equal.
- A file written by a different Godot version gets a warning, because the map
  comes from Godot's generator. `QCoreDirector.replay` itself rejects a log
  from a different Q-Core version.
- A run file replays only under the game rules it was recorded with. The
  `rules` line holds `RunState.RULES_VERSION`, and a file saved under other
  rules is rejected at line 2 before any replay: `run file was saved with rules
  version X, this build uses Y`. A file in the older `dungeon-run 1` format has
  no rules line and is rejected at line 1 with `run file has no rules version`.
  Bump `RULES_VERSION` with every change that can make saved inputs replay
  differently (`docs/dungeon.md`, D6).

## How a run stays reproducible

- A run is a pure function of its seed and the list of player inputs
  (`m:N`, `a:E`, `w`, ...; `RunState.inputs_text()`).
- The map of floor `f` comes from a `RandomNumberGenerator` seeded with
  `QCoreDirector.stream_seed("map:f<f>")`, so it follows from the run seed
  through Q-Core's `SeededRng` and writes nothing to the director log.
- The rules live in node-free scripts under `scripts/game/` (`dungeon_map.gd`,
  `run_state.gd`). `scripts/view/` only draws them and reads the keyboard.

## Headless verification

After building the debug extension, import the project and run the check
(adjust the Godot binary path to your installation):

```bash
mkdir -p examples/dungeon/.godot
echo "res://qcore.gdextension" > examples/dungeon/.godot/extension_list.cfg
godot --headless --path examples/dungeon --import
godot --headless --path examples/dungeon --script res://tests/headless_check.gd
```

Godot 4.8 aborts when the first import of a clean checkout discovers a new extension, so
the first two lines list it beforehand.

Expected: exit code `0`, with one `PASS:` line per check. The script verifies:

- The same seed and floor give the same map, and the floor-1 map of seed 42
  matches a pinned md5, so a second process (or a change to the generator)
  that gives a different map fails.
- Floors 2 and 3 differ from floor 1, and seed 43 differs from seed 42.
- 90 floors (seeds 1–30, floors 1–3) have enough rooms, are fully connected,
  and have reachable stairs away from the start.
- Scripted inputs give the same event log twice. Replaying the recorded inputs
  from the seed rebuilds the log. A wall bump keeps the position and spends the
  turn, and an unknown input is rejected.
- Map seeding writes nothing to the director log.
- Seeds 1–30 spawn rats, guard pairs and brutes.
- A deterministic bot runs seed 42 and must lose. It walks to the nearest enemy
  and waits next to it. Its event log and director log (without the `version`
  header line, which names the Q-Core version) match pinned md5s, which fails on any
  change to enemy order, spawns, events or decisions. Running it
  twice gives the same logs, `QCoreDirector.replay` accepts its log, replaying
  its inputs rebuilds both logs, and no input is accepted once the run is lost.
  Seed 7 gives a different director log.
- An enemy that sees the player and then loses sight keeps it in mind for
  exactly three turns: `PlayerGone` and the `lost` event come on the third turn.
- On seeds 1–30, floors 1–3, every world factor changes the floor as listed
  above (sight, pack size and strength, extra enemies, chests, traps, luck), and
  every factor is both on and off somewhere. Every enemy of a storm floor, and
  only those, has decoherence 0.4.
- Seed 2 floor 1 is a storm floor: each enemy's decoherence is in the director
  log, which replays, and a guard there that sees the player chases with about
  0.50 instead of 0.66.
- A Brute has 5 HP and 2 damage. Fought by direct combat calls at attack 1, a
  straight duel is won with 2 HP after 5 hits, and an ambush wins unless a
  shield blocks a hit. A duel on seed 42 with the director deciding the Brute's
  intent (it flees once after a hit) matches a pinned event log.
- A chest rolls a table item through `roll_loot`, the same item for the same
  seed.
- A stairs bot (it walks to the stairs, attacks what is in the way and drinks a
  potion at 4 HP) wins on seed 12 through floors 1–3. Its event log matches a
  pinned md5, replaying its inputs rebuilds the run, its director log replays,
  and no input is accepted after the win.
- Taking the stairs at 5, 9 and 10 HP enters floor 2 with 8, 10 and 10 HP, and a
  `heal` event appears only when the HP rises.
- The run files of the winning and the losing bot runs pass both checks. A
  saved file reads back unchanged. A tampered decision is rejected at exactly
  the changed line. A changed input fails the full-run replay. A file without
  the header is rejected at line 1. A file with another rules version, or with
  none, is rejected by name at the rules line or the header.
- `scenes/main.tscn` loads and shows the new-run screen. Starting seed 42
  hides it, and Space spends a turn. F3 and F4 turn on the overlays. F9 reports
  the replay OK, and F10 shows the rejection at the changed line. The side
  panel names the storm on seed 2 and not on seed 42. P without
  a potion says so and spends no turn. A won run shows the escape title, and
  Enter reopens the new-run screen.

## Manual checklist (GUI)

- [ ] The window opens at 1000x640 on the new-run screen. A seed starts that
      run, a non-number shows an error, and empty starts a random run.
- [ ] The map, the floor title and the side panel (stats, F3/F4 state, world
      list, messages) do not overlap or clip.
- [ ] F8 saves a run (the panel shows the path), F9 says `Replay OK`, F10 says
      `changed line N` and `REJECTED at line N` with the same N.
- [ ] F3 puts intent letters over enemies, and hovering an enemy shows four
      bars. F4 lists the world factors.
- [ ] Arrow keys and WASD move the blue square. Walls block it and count as a
      turn (`bump`).
- [ ] Shift+direction shows `attack:none`, and Space shows `wait`.
- [ ] Stepping on the yellow tile shows `stairs`, and below full HP "You catch your
      breath" with the new HP.
- [ ] Chests, items and traps are drawn. Stepping on them opens, picks up or
      hurts as described, and the side panel counts potions, shields, gold and
      attack. P drinks a potion.
- [ ] The stairs lead to floors 2 and 3. The stairs of floor 3 show
      "YOU ESCAPED!".
- [ ] Enemies are drawn in their colours. They move, chase and attack, and your
      HP drops. At 0 HP, "YOU DIED" shows and Enter starts a new run.
