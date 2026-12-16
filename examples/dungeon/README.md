# Q-Core dungeon (Godot 4 example)

A small turn-based roguelike in which the quantum director
([`QCoreDirector`](../../bindings/godot)) runs the systems behind the game. The
player never sees a qubit. Design: [`docs/dungeon.md`](../../docs/dungeon.md)
(M20).

> **Status: slice 2 of 8.** So far the project has the map generator, the run
> state, a single floor and a player who moves, attacks thin air and waits.
> Enemies, the director's decisions, floors, loot, the full view and replay come
> in later slices (#293–#296).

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

## How to play (so far)

- Arrows or WASD move one tile. Each key press is one turn.
- Hold **Shift** with a direction to attack that tile.
- **Space** waits a turn.
- The yellow tile is the stairs. Each run starts from the current time as its
  seed, which is shown at the top.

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
godot --headless --path examples/dungeon --import
godot --headless --path examples/dungeon --script res://tests/headless_check.gd
```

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
- `scenes/main.tscn` loads, runs a frame and turns a key press into a turn.

## Manual checklist (GUI)

- [ ] The window opens at 1000x640. The map is drawn fully, with the status
      line above it.
- [ ] Arrow keys and WASD move the blue square. Walls block it and count as a
      turn (`bump`).
- [ ] Shift+direction shows `attack:none`, and Space shows `wait`.
- [ ] Stepping on the yellow tile shows `stairs`.
