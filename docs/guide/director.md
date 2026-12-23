# Quantum director for games

`qcore-director` turns seeded [`Session`](sessions.md) runs into game-side
decisions — enemy intents, correlated enemy packs, correlated world factors,
luck-shifted loot rolls, and a versioned replay log — and `bindings/godot`
exposes the same API to GDScript as `QCoreDirector`. C programs reach it through
[`qcore.h`](c.md).

## What it is for — and what it is not

Use the director when a game wants one small, deterministic model for enemy
moods, correlated pack behaviour, correlated world generation and verifiable
replays without exposing qubits to the player.

Said plainly:

- It gives **no rendering or frame-rate benefit**, and Q-Core makes no claim of
  quantum advantage.
- At these sizes (2 to 16 qubits per decision), every distribution the director
  produces is classically reproducible by ordinary code.
- What the quantum representation buys is uniformity: events **compose and
  cancel exactly** because rotations add in amplitude space rather than
  rescaling probabilities, **correlation is a single tunable number**
  (`strength`), and **every run replays bit for bit** from a seed and a plain
  text log.

## Streams and seeds

Adding an enemy or calling the director in a different order never changes any
other enemy's decisions.

- Each decision is a pure function of `(run_seed, stream_key, counter, events)`
  (worlds use `(run_seed, stream_key)` with no counter).
- Stream seeds are derived by `stream_seed(run_seed, key)` — a 64-bit FNV-1a
  hash of `key` mixed with `run_seed` and drawn once from `SeededRng`.
- Each decision runs on a fresh, short-lived `Session`, so independent streams
  can be processed in any order without affecting one another.
- Keys must be non-empty and contain no whitespace, `,` or `#`.

## Enemy intent and events

An enemy's intent lives on two qubits (`INTENT_QUBITS = 2`) in Q-Core's
little-endian basis order (`bit0 | (bit1 << 1)`):

| Index | Basis | `Intent` | Default base weight |
|---|---|---|---|
| `0` | `\|00⟩` | `Patrol` | `0.55` |
| `1` | `\|01⟩` | `Chase` | `0.15` |
| `2` | `\|10⟩` | `Flee` | `0.15` |
| `3` | `\|11⟩` | `Ambush` | `0.15` |

Each enemy has a `Disposition` (four non-negative finite weights, not all zero;
`Disposition::default()` uses `[0.55, 0.15, 0.15, 0.15]`) and a queue of
pending `Event`s applied since its last decision. `prepare_distribution` builds
the base state with uniformly controlled `Ry` rotations, then each event
applies fixed single-qubit `Ry` rotations scaled by `magnitude` in `0.0..=4.0`:

| `EventKind` | Rotation per unit magnitude `(qubit, radians)` |
|---|---|
| `NoiseHeard` | `(0, +0.45)`, `(1, +0.25)` |
| `PlayerNear` | `(0, +0.90)`, `(1, -0.35)` |
| `Damaged` | `(0, -0.50)`, `(1, +0.90)` |
| `AllyDown` | `(1, +0.75)` |
| `PlayerGone` | `(0, -0.90)`, `(1, +0.35)` |

Because every event uses only single-qubit `Ry` gates, all events commute and
`PlayerGone` is the exact inverse of `PlayerNear` at equal magnitude: applying
`PlayerNear` followed by `PlayerGone` returns the intent distribution to its
base within `1e-12`.

**Tuning note:** magnitudes are strong at `1.0` because `Ry` rotates
amplitudes, not probabilities. On the default disposition, a single `Damaged`
event at magnitude `1.0` takes `P(Chase)` from `0.15` down to `0.0026`, and
`PlayerGone` alone moves `P(Flee)` to `0.43`. Treat the angle table in
`intent.rs` as starting data to tune with real play, and use small magnitudes
(for example `0.2–0.5`) when you want gentle nudges.

Call `intent_distribution` (on `Director`, `QCoreDirector`, or as a standalone
function) to inspect the exact `[Patrol, Chase, Flee, Ambush]` probabilities
before deciding, without draining pending events or writing to the log. Calling
`decide` samples one `Intent`, drains the stream's pending events and advances
its counter.

## Packs

Up to four enemies (`MAX_PACK_MEMBERS = 4`, at most 8 qubits) can decide
together on one shared `Session` with `decide_pack(pack_key, member_keys,
strength)`.

Each member prepares its own disposition and pending events on its two qubits.
`strength` (range `0.0..=1.0`) is the chance that a follower copies the leader's
(member `0`'s) intent. Otherwise the follower decides from its own disposition and
events: given the leader's intent `l`, follower `j` draws from
`(1 − strength)·P_j + strength·[f = l]`, where `P_j` is its `intent_distribution`.
`strength = 0.0` leaves members independent, `1.0` makes the whole pack act together,
and the chance that all members agree rises steadily in between. `Director::decide_pack`
drains every member's pending events and advances `pack_key`'s counter, leaving
each member's individual counter untouched.

## Decoherence

A key can carry a decoherence strength `d` in `0.0..=1.0` (`Director::set_decoherence(key,
d)`, read back with `decoherence(key)`). It models the intent register passing through a
two-qubit depolarizing channel before it is measured, `ρ → (1 − d)ρ + d·I/4`, so the
key's decisions draw from

`Q = (1 − d)·P + d/4`

where `P` is the distribution from its disposition and events. At `d = 1` the intent
ignores both: every intent has probability `1/4`. A game uses it for a condition that
makes enemies act less on what they see, such as the dungeon's storm floors
([A dungeon run by the director](dungeon.md)). A guard that sees the player chases with
`0.66`; at `d = 0.4` with `0.6·0.66 + 0.1 ≈ 0.50`.

- **Same seed, same draws.** For `d > 0` the decision computes `P` exactly, mixes it into
  `Q`, prepares `Q` with `prepare_distribution` on the same stream seed and measures the
  same two qubits. Only the prepared state differs; there is no density-matrix session.
- **`d = 0` is today's path.** It is the default, and every decision per seed is bit for
  bit what it was before decoherence existed.
- **Persistent per key,** like the disposition, until set again. A value outside
  `0.0..=1.0` or not finite is `InvalidDecoherence`.
- **`intent_distribution` returns `Q`,** the distribution the next decision actually
  draws from.
- **Packs** apply each member's own `d` to that member's distribution before the
  coupling: the leader draws from its `Q`, and a follower from
  `(1 − strength)·Q_j + strength·[f = l]`. When every member has `d = 0` the pack runs
  exactly as before.

The free functions `intent_distribution_with_decoherence`,
`decide_intent_with_decoherence`, `pack_distribution_with_decoherence` and
`decide_pack_with_decoherence` do the same without a `Director`.

## World generation

A `WorldSpec` lists `1..=16` named boolean `Factor`s (`MAX_WORLD_FACTORS = 16`,
each with a prior probability in `0.0..=1.0`) and directed `Link { from, to,
strength }` entries (`strength` in `-1.0..=1.0`).

`generate_world` prepares each factor qubit with `Ry(2 · asin(√prior))`,
applies each link in listed order as a controlled `Ry(strength · π)` on `to`
controlled by `from`, and measures qubits `0..n` in specification order.
Because the link strength is an angle scale rather than a probability shift,
use `strength_for(prior_to, p_if_on)` to compute the exact link strength that
gives `P(to = 1 | from = 1) = p_if_on` for a factor with a single incoming
link. When multiple links target the same factor, their controlled `Ry` gates
commute and their angles add for every active source.

Factor names logged through `Director::generate_world` must be non-empty and
contain no whitespace, `,`, `:`, `=` or `>`.

## Loot and luck

A `LootTable` holds `2`, `4`, `8` or `16` items ordered from most common
(index `0`) to rarest (highest index). Only power-of-two sizes are accepted so
that luck rotations never leak probability mass into unused padding states.

`roll_loot` prepares the item weights with `prepare_distribution`, applies
`Ry(+LOOT_ANGLE * luck)` (`LOOT_ANGLE = 0.6`) to every qubit for `luck` in
`-1.0..=1.0`, and measures. On `LootTable::sample()` (`[0.55, 0.25, 0.15,
0.05]`), `P(legendary)` is `0.05` at `luck = 0.0`, `0.27` at `luck = 1.0`, and
`0.0003` at `luck = -1.0`.

To fold a realised world factor into a roll, call `luck_with_world(luck,
&world, factor_name, bonus)`: if `factor_name` is `true` in `world`, it adds
`bonus` and clamps the result to `-1.0..=1.0`.

## Log and replay

Every stateful call on `Director` appends one `\n`-terminated line to a plain
text log (no external serialization dependency):

- **Header (lines 1–3):** `qcore-director-log 1` (format version),
  `version <crate-version>`, and `seed <run_seed>`.
- **Body lines:** `disposition`, `decoherence`, `event`, `decide`, `pack`, `world` and
  `loot`.
  Floats use Rust's shortest round-trip decimal formatting.

`Director::replay(text)` (and `Director::from_log(text)`, which also returns
the reconstructed `Director`) verifies the format header, checks that the
logged Q-Core version matches the current crate version (reproducibility is
guaranteed only for the version that wrote the log), replays every decision
from `run_seed`, and checks every counter and outcome. Any tampered or
desynchronised decision returns `ReplayError::Mismatch` with its 1-based line
number — serving both as a network-sync check and as a server-side cheat check.

**Regrouping rule:** because stream seeds are keyed independently, lines
belonging to independent keys may be regrouped or reordered arbitrarily as long
as each key's own lines keep their relative order. A `pack` line is the one
cross-key dependency: it reads and drains its member keys' dispositions and
pending events, so those member lines must precede the `pack` line. A `decoherence
<key> <d>` line belongs to its key's stream like a `disposition` line, and a `pack` line
also depends on its members' `decoherence` lines.

The `decoherence` line did not change the format version (`qcore-director-log 1`): every
older log still replays, and a build from before the line rejects a log that holds one
at that line.

## Rust example

<!-- example: crates/qcore-director/examples/director.rs -->
```rust
//! Run the quantum director: enemy intent, a correlated pack, a world,
//! luck-adjusted loot, and log replay with tamper detection.
//!
//! `cargo run -p qcore-director --example director`

use qcore_director::{
    luck_with_world, strength_for, Director, Disposition, Event, EventKind, Factor, Link,
    LootTable, ReplayError, WorldSpec,
};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dir = Director::new(42);

    // Single-enemy intent: base disposition nudged by a PlayerNear event.
    dir.set_disposition("goblin", Disposition::new([0.1, 0.5, 0.2, 0.2])?)?;
    dir.push_event("goblin", Event::new(EventKind::PlayerNear, 0.8)?)?;
    let intent = dir.decide("goblin")?;
    println!("goblin intent: {intent}");

    // Correlated two-member pack.
    let pack = dir.decide_pack("pack_1", &["goblin", "scout"], 0.7)?;
    println!("pack intents: {pack:?}");

    // Two-factor world: a storm lifts richness from 0.25 to 0.75.
    let link_strength = strength_for(0.25, 0.75)?;
    let spec = WorldSpec::new(
        vec![
            Factor {
                name: "storm".into(),
                prior: 0.8,
            },
            Factor {
                name: "richness".into(),
                prior: 0.25,
            },
        ],
        vec![Link {
            from: 0,
            to: 1,
            strength: link_strength,
        }],
    )?;
    let world = dir.generate_world("world_1", &spec)?;
    println!(
        "world: storm={}, richness={}",
        world.get("storm").expect("storm is in spec"),
        world.get("richness").expect("richness is in spec"),
    );

    // Loot roll with world richness folded into luck.
    let table = LootTable::sample();
    let luck = luck_with_world(0.2, &world, "richness", 0.4)?;
    let idx = dir.roll_loot("chest_1", &table, luck)?;
    println!("loot: {} (luck {luck:.1})", table.items()[idx].name);

    // Replay verifies every counter and outcome; tampering reports the line.
    let log = dir.log();
    print!("\n{log}\n");

    let report = Director::replay(&log)?;
    println!(
        "replay ok: {} lines, {} decisions",
        report.lines, report.decisions
    );

    let tampered = log.replacen("decide goblin 0 Chase", "decide goblin 0 Patrol", 1);
    match Director::replay(&tampered) {
        Err(ReplayError::Mismatch {
            line,
            logged,
            replayed,
        }) => {
            println!("tampered rejected at line {line}: logged {logged}, replayed {replayed}");
        }
        other => return Err(format!("expected mismatch on tampered log, got {other:?}").into()),
    }

    Ok(())
}
```

prints

<!-- output: crates/qcore-director/examples/director.rs -->
```text
goblin intent: Chase
pack intents: [Chase, Chase]
world: storm=true, richness=false
loot: rare (luck 0.2)

qcore-director-log 1
version 0.20.0
seed 42
disposition goblin 0.1 0.5 0.2 0.2
event goblin PlayerNear 0.8
decide goblin 0 Chase
pack pack_1 0 0.7 goblin,scout Chase,Chase
world world_1 f=storm:0.8,richness:0.25 l=0>1:0.33333333333333326 10
loot chest_1 0 0.2 0.55,0.25,0.15,0.05 2

replay ok: 9 lines, 4 decisions
tampered rejected at line 6: logged Patrol, replayed Chase
```

## The GDScript surface

In Godot 4 (see [Games in Godot](godot.md) for building the extension),
`QCoreDirector` wraps `qcore_director::Director`. The snippet below is a
verbatim slice of `_run_director_sequence` in
[`examples/godot-puzzle/tests/headless_check.gd`](../../examples/godot-puzzle/tests/headless_check.gd):

```gdscript
func _run_director_sequence() -> Dictionary:
	var dir := QCoreDirector.create(42)
	if dir == null:
		return {"error": "QCoreDirector.create(42) returned null"}

	var disp_res: Dictionary = dir.set_disposition("goblin", PackedFloat64Array([0.1, 0.5, 0.2, 0.2]))
	var ev_res: Dictionary = dir.push_event("goblin", "PlayerNear", 0.8)
	var dist: PackedFloat64Array = dir.intent_distribution("goblin")
	var intent: String = dir.decide("goblin")
	var pack: PackedStringArray = dir.decide_pack("pack_1", PackedStringArray(["goblin", "scout"]), 0.7)
	var factors: Array = [
		{"name": "storm", "prior": 0.8},
		{"name": "richness", "prior": 0.25},
	]
	var links: Array = [
		{"from": 0, "to": 1, "strength": 0.35},
	]
	var world: Dictionary = dir.generate_world("world_1", factors, links)
	var loot_names := PackedStringArray(["common", "uncommon", "rare", "legendary"])
	var loot_weights := PackedFloat64Array([0.55, 0.25, 0.15, 0.05])
	var loot: Dictionary = dir.roll_loot("chest_1", loot_names, loot_weights, 0.5)
	return {
		"seed": dir.run_seed(),
		"disp_res": disp_res,
		"ev_res": ev_res,
		"dist": dist,
		"intent": intent,
		"pack": pack,
		"world": world,
		"loot": loot,
		"log": dir.log(),
	}
```

| Method | Returns | On failure |
|---|---|---|
| `QCoreDirector.create(seed: int = 0)` | `QCoreDirector` | `null` |
| `run_seed()` | `int` | — |
| `log()` | `String` | — |
| `set_disposition(key: String, weights: PackedFloat64Array)` | `Dictionary` (`{}`) | `{"error": String}` |
| `set_decoherence(key: String, d: float)` | `Dictionary` (`{}`) | `{"error": String}` |
| `decoherence(key: String)` | `float` (`0.0` when unset) | — |
| `push_event(key: String, kind: String, magnitude: float)` | `Dictionary` (`{}`) | `{"error": String}` |
| `intent_distribution(key: String)` | `PackedFloat64Array` | empty array |
| `decide(key: String)` | `String` | `""` |
| `decide_pack(pack_key: String, member_keys: PackedStringArray, strength: float)` | `PackedStringArray` | empty array |
| `generate_world(key: String, factors: Array, links: Array)` | `Dictionary` (`{name: bool, ...}`) | `{"error": String}` |
| `roll_loot(key: String, names: PackedStringArray, weights: PackedFloat64Array, luck: float)` | `Dictionary` (`{"index": int, "name": String}`) | `{"error": String}` |
| `QCoreDirector.replay(text: String)` | `Dictionary` (`{"lines": int, "decisions": int}`) | `{"error": String}` (and `"line": int` when known) |

No method panics across the FFI boundary: every failure also logs via
`godot_error!`. GDScript `int` seeds are converted to Q-Core `u64` by exact bit
pattern, so GDScript and Rust produce byte-identical logs for the same calls.

## Limits

- **Register bounds:** at most 4 qubits (`16` outcomes) per `prepare_distribution`
  or `LootTable` (`2`, `4`, `8` or `16` items), at most 4 members (`8` qubits)
  per pack, and at most 16 factors (`16` qubits) per world.
- **Measured cost (indicative):** release-mode timings on a 20-thread Linux
  machine (`nproc = 20`, 2026-12-16, measured under heavy background load;
  median of 5 runs): `decide` (1 intent, 2 qubits, 10 000 calls/run) **1.99 µs/call**,
  `roll_loot` (16 items, 4 qubits, 10 000 calls/run) **11.04 µs/call**,
  `decide_pack` (4 members, 8 qubits, 10 000 calls/run) **19.77 µs/call**, and
  `generate_world` (16 factors, 8 links, 16 qubits, 1 000 calls/run) **2666.06 µs/call**
  (~2.7 ms, run once per level rather than per frame).
- **Tuned by one game:** the M20 dungeon tuned the magnitudes it passes and kept
  the event rotation table in `intent.rs` and `LOOT_ANGLE` in `loot.rs`
  ([`docs/dungeon.md`](../dungeon.md), D8). Its play-test led to the copying
  pack coupling (#307). Decoherence has one user so far, the dungeon's storm at
  `d = 0.4` ([`docs/game-noise.md`](../game-noise.md), delivery record); no play-test
  has judged that value apart from the rest of the storm floor.
- **Log format:** plain text only (no compact binary encoding yet).

Next: [A dungeon run by the director](dungeon.md).
