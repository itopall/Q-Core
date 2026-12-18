# Games in Godot

Q-Core ships a Godot 4 extension, [`bindings/godot`](../../bindings/godot), and a small
playable puzzle on top of it, [`examples/godot-puzzle`](../../examples/godot-puzzle).
The extension exposes `QCoreSession`, a live [session](sessions.md), `QCorePuzzle`,
the rules of a circuit puzzle, and `QCoreDirector` for game-side enemy intent, packs,
worlds, loot and replay logs (see [Quantum director](director.md)). Use it when
the quantum behaviour is the game: superposition that collapses when measured,
interference that the player has to arrange, the same seed giving the same outcome on
every machine. It does not speed up rendering or frame rates, and a game that needs no
quantum mechanics gains nothing from it.

## Build and open the project

The extension is a Rust crate with its own manifest, outside the Cargo workspace. It
needs Rust 1.94 or newer and Godot 4.1 or newer (it was compiled against the 4.6 API
and loads in 4.8).

```bash
cargo build --release --manifest-path bindings/godot/Cargo.toml
godot --path examples/godot-puzzle
```

The project's `qcore.gdextension` file points at
`bindings/godot/target/{debug,release}/`. Only Linux was built and loaded; the macOS
and Windows paths in that file are untested.

The extension depends on the `godot` crate (godot-rust), which is MPL-2.0 licensed; the
dependency stays in the binding's own manifest and does not reach the workspace.

## The puzzle

The player places gates on a board of up to four qubits to turn |0…0⟩ into a target
outcome distribution. Four levels ship with it:

1. **Flip** — one qubit, only `X`: reach |1⟩.
2. **Coin** — one qubit, only `H`: an even 50/50 split.
3. **Bell** — two qubits, `H` and `CX`: outcomes `00` and `11` at one half each.
4. **Interference** — one qubit, `H` and `Z`: reach |1⟩. `H` `Z` `H` does it; `H` `H`
   does not, which is the point.

A level is solved when the largest difference between the exact probabilities and the
target is at most `1e-6`. The check uses exact probabilities, never sampled counts, so a
correct board cannot fail by chance. **Measure** runs the placed circuit once with the
seed in the seed field and shows one outcome; it never decides a win. Outcomes are
shown as bitstrings with the highest qubit first; inside Q-Core qubit `q` is bit `q` of
the outcome index.

## The GDScript surface

```gdscript
var puzzle := QCorePuzzle.new()
puzzle.load_level(2)                      # Bell
puzzle.place(0, 0, "H")                   # column, qubit, gate
puzzle.place(1, 0, "CX", 1)               # control 0, target 1
var result: Dictionary = puzzle.evaluate()
print(result["solved"], result["probabilities"])
print(puzzle.measure(7))                  # one outcome index, seed 7

var session := QCoreSession.create(2, 7)  # null (and an engine error) on failure
session.apply_gate("H", PackedInt64Array([0]))
print(session.probabilities())
```

- `QCorePuzzle`: `level_count()`, `load_level(index)`, `level_info()` (qubits, columns,
  allowed gates, target, budget, tolerance), `place(column, qubit, gate, partner)`,
  `clear(column, qubit)`, `evaluate()` and `measure(seed)`.
- `QCoreSession`: `create(num_qubits, seed)`, `apply_gate(name, qubits)`,
  `measure(qubit)`, `reset(qubit)`, `probabilities()`, `probability(qubit)` and
  `amplitudes()` (real and imaginary parts in pairs).
- The gates are `H`, `X`, `Z`, `S`, `T`, `CX` and `CZ`.
- A call that can fail returns a `Dictionary` with an `error` key (and the engine logs
  the message), or the documented empty value; nothing panics into the engine.
- A seed is a 64-bit integer, and the same seed with the same placed circuit gives the
  same outcome, as for [`run` and sessions](circuits.md) everywhere else.

## Checking it

`examples/godot-puzzle/tests/headless_check.gd` loads every level, places its reference
solution and asserts that it solves the level, and runs the scene's handlers without
a window:

```bash
godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd
```

What a script cannot check — the layout, the bar chart, the mouse flow — is the manual
checklist in the project's README.

## Limits

- Up to four qubits; noiseless levels run on the state vector, the two noisy levels on
  the density matrix with a depolarizing error after every gate.
- One puzzle with twelve levels in four chapters (`qcore_game::chapters()`); the window
  does not group them by chapter or show the noise yet (M26, `docs/game-noise.md`).
- No Unity, C ABI or WebAssembly binding.
- Linux only has been built and loaded.

Next: [Quantum director](director.md).
