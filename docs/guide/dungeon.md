# A dungeon run by the director

[`examples/dungeon`](../../examples/dungeon) is a small turn-based roguelike in Godot 4.
The [quantum director](director.md) runs the systems behind it:

- every enemy's intent,
- each floor's conditions,
- every loot drop.

The player never sees a qubit unless they open a debug overlay. The page shows how a game
hands its decisions to `QCoreDirector`, keeps a whole run reproducible from one seed, and
proves afterwards that a run was not edited. The design record is
[`docs/dungeon.md`](../dungeon.md).

The quantum model buys a compact description and replayable, checkable decisions. It
does not buy speed: at these sizes every distribution could be produced classically.

## Build and play

```bash
cargo build --manifest-path bindings/godot/Cargo.toml
godot --path examples/dungeon
```

A project run from the editor or the command line loads the debug library. An exported
build loads the release library (`cargo build --release`).

The new-run screen takes a seed; leave it empty and the clock picks one. Each key press
is one turn:

- Arrows or WASD move one tile; moving into an enemy attacks it.
- **Shift** with a direction attacks that tile.
- **Space** waits a turn.
- **P** drinks a potion.

Take the stairs on floor 3 to win; the run is lost when your HP reaches 0. The project's
README lists every tile, item and key.

## What the director decides

Every decision has its own stream key, so adding a chest never changes an enemy's next
intent:

| What | Stream key | Director call |
|---|---|---|
| A floor's conditions | `world:f<f>` | `generate_world`, when the floor is entered |
| The map layout | `map:f<f>` | `stream_seed` only: the seed of Godot's `RandomNumberGenerator` |
| Spawns | `spawn:f<f>` | `stream_seed` only |
| A lone enemy | `f<f>:e<i>` | `set_disposition` at spawn, then `push_event` and `decide` |
| A guard pack | `f<f>:pack<j>` | `decide_pack` over its members' keys |
| A chest | `loot:f<f>:c<k>` | `roll_loot` |
| A kill drop | `loot:f<f>:e<i>` | `roll_loot` (guards and brutes) |

**Enemies.** Each enemy type has a base disposition over `[Patrol, Chase, Flee, Ambush]`:

| Enemy | Disposition | HP | Damage |
|---|---|---|---|
| Rat | `[0.60, 0.20, 0.15, 0.05]` | 2 | 1 |
| Guard | `[0.55, 0.25, 0.05, 0.15]` | 4 | 2 |
| Brute | `[0.40, 0.35, 0.05, 0.20]` | 8 | 3 |

Game events reach the director through `push_event`:

| Game event | Director event | Magnitude |
|---|---|---|
| The player comes into sight (5 tiles, 3 when dark; clear line) | `PlayerNear` | 0.9 |
| The player stays out of sight for three turns | `PlayerGone` | 0.9 |
| The player attacks or opens a chest within 6 tiles | `NoiseHeard` | 0.3 |
| The enemy is hit | `Damaged` | damage / max HP |
| A pack mate or room mate dies | `AllyDown` | 0.5 |

An enemy decides again only when an event arrived since its last decision, or after
three turns on the same intent. Each intent is one action per turn:

- **Patrol** walks between waypoints in the enemy's room.
- **Chase** walks a shortest path to the player and attacks when adjacent.
- **Flee** steps away from the player.
- **Ambush** waits and hits for +1 when the player comes adjacent.

`PlayerGone` has the same magnitude as `PlayerNear`, so an enemy that loses the player for
good returns exactly to its base mood.

A guard pack decides together with `decide_pack` at strength 0.5. The first living member
decides for the whole pack.

**Floors.** `generate_world` sets five linked factors on each floor:

| Factor | Effect |
|---|---|
| `dark` | sight radius 3 |
| `alarm` | packs of three guards |
| `crowded` | two extra enemies |
| `rich` | one extra chest and loot luck +0.3 |
| `traps` | three spike tiles |

The links are `alarm → crowded`, `dark → traps` and `rich → traps`, so an alarm floor is
also likely crowded.

**Loot.** Loot rolls over potion, gold, shield and whetstone with weights
`[0.45, 0.25, 0.18, 0.12]`. Luck is 0.1 per floor below the first, plus 0.3 on a rich
floor; it moves probability toward the rarer items.

## A whole run from one seed

A run is a pure function of its seed and the list of player inputs. Nothing reads the
clock, the frame time or an unseeded random number. Enemies live in an array and always
act in spawn order. Combat has no roll.

The map is not a director decision, but its seed still comes from the run seed through
the director, without writing a log line:

```gdscript
var director := QCoreDirector.create(seed_value)
var map_seed: int = director.stream_seed("map:f1")   # same seed, same map
var world: Dictionary = director.generate_world("world:f1", WORLD_FACTORS, WORLD_LINKS)
var intent: String = director.decide("f1:e0")        # "Patrol", "Chase", "Flee" or "Ambush"
```

## Run files and the cheat check

**F8** saves the run, and **Enter** after a run ends saves it too, as a text file in
`user://runs/`:

```text
dungeon-run 2
rules <game-rules version>
godot <Godot version>
seed <run seed>
inputs m:N m:E a:S w p ...
director
<the QCoreDirector log, verbatim>
```

**F9** checks a run twice:

1. `QCoreDirector.replay` rebuilds every director decision from the seed and the logged
   events.
2. The full-run replay plays the inputs again from the seed and compares the rebuilt
   director log line by line. This also catches edits outside the director: the map,
   the spawns, the turn order.

**F10** is the tamper demo. It flips the first decision in a copy of the file, and the
check rejects the copy at exactly that line.

A run file replays only under the game rules it was recorded with. The `rules` line
holds the game-rules version, and a file saved under other rules is rejected before any
replay with `run file was saved with rules version X, this build uses Y`. A file written
by a different Godot version gets a warning, because the map comes from Godot's generator.

**Debug overlays.** **F3** shows each enemy's intent, and hovering an enemy shows its
exact distribution from `intent_distribution`. **F4** lists the floor's factors.

## Tuned by play

The magnitudes, the rat's disposition and the pack strength above were set by four
recorded play-test runs, not by guesswork. The record is in
[`docs/dungeon.md`](../dungeon.md), D8, with the distributions before and after each
change. Three findings matter to any game that uses the director:

- **An enemy that forgets the player the turn the sight line breaks makes sneaking
  safe.** Delaying `PlayerGone` by three turns kept the cancellation property and fixed
  it.
- **Packs need a coupling that copies.** The M19 coupling rotated a follower's intent
  bits by a controlled `Ry(strength × π)`. With it, agreement peaked near strength 0.5
  and then fell: three guards that see the player agreed 0.51 at 0.5 and 0.41 at 0.6.
  Since #307 a follower copies the leader's intent with probability `strength`, so
  agreement keeps rising with it. At the dungeon's 0.5, three guards in sight now agree
  0.58.
- **Most of the tuning fits in the magnitudes the game passes.** The crate's event angle
  table and `LOOT_ANGLE` were kept, and decisions per seed are unchanged for every other
  user of the crate.

## Checking it

```bash
godot --headless --path examples/dungeon --script res://tests/headless_check.gd
```

The headless check covers:

- map determinism and connectivity;
- the input rules;
- pinned event and director logs of a scripted bot run;
- the three-turn sight memory;
- every world factor's effect;
- a scripted winning run;
- the run file, replay and tamper rejection;
- the scene's keys without a window.

What a script cannot check (the look, the feel and the keyboard) is the manual checklist
in the project's README.

## Limits

- Placeholder art: shapes and text.
- No sound, no save games, no networking. The run file is the sync format a networked
  game would send.
- Built and played on Linux only.
- No CI job runs the headless check yet.
- The pack strength stays at 0.5 from the play-test with the old coupling. With the
  copying coupling a higher strength is the next thing to try in play.

Next: [Rust](rust.md).
