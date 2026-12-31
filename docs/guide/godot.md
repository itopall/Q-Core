# Games in Godot

Q-Core ships a Godot 4 extension, [`bindings/godot`](../../bindings/godot), and a small
playable puzzle on top of it, [`examples/godot-puzzle`](../../examples/godot-puzzle).
The extension exposes `QCoreSession`, a live [session](sessions.md), `QCorePuzzle`,
the rules of a circuit puzzle, and `QCoreDirector` for game-side enemy intent, packs,
worlds, loot and replay logs (see [Quantum director](director.md)). To put sessions into a
game of your own, start with [Making a game with QCoreSession](godot-games.md). Use it when
the quantum behaviour is the game: superposition that collapses when measured,
interference that the player has to arrange, the same seed giving the same outcome on
every machine. It does not speed up rendering or frame rates, and a game that needs no
quantum mechanics gains nothing from it.

## Build and open the project

Releases after 0.22.0 carry ready libraries for Linux and Windows,
and later ones for Android too ([how to add them](godot-games.md#add-the-extension)); the example projects here build
their own. The extension is a Rust crate with its own manifest, outside the Cargo workspace. It
needs Rust 1.94 or newer and Godot 4.6 or newer (it is compiled against the 4.6 API, and an
older Godot refuses it; CI runs it in 4.8).

```bash
cargo build --release --manifest-path bindings/godot/Cargo.toml
godot --path examples/godot-puzzle
```

The project's `qcore.gdextension` file points at
`bindings/godot/target/{debug,release}/`. CI builds and loads the extension on Linux and
Windows; the macOS paths in that file are untested.

The extension depends on the `godot` crate (godot-rust), which is MPL-2.0 licensed; the
dependency stays in the binding's own manifest and does not reach the workspace.

## The puzzle

The player places gates on a board of up to four qubits to turn |0…0⟩ into a target
outcome distribution. Twelve levels ship with it, in four chapters
(`qcore_game::chapters()`); the window lists them grouped by chapter, in play order:

| Chapter | Levels | What it teaches |
|---|---|---|
| Basics | Flip, Coin, Two Coins | `X` flips a qubit, `H` splits it 50/50 |
| Entanglement | Bell, Anti-Bell, GHZ | `H` then `CX` correlates qubits |
| Interference | Interference, Half Turns, Eighth Turns, Kickback | phases cancel: `H` `Z` `H` reaches \|1⟩ where `H` `H` does not, `S S = Z`, `T T T T = Z`, and phase kickback through `CX` |
| Noise | Fragile Bell, Fragile GHZ | every gate costs fidelity |

A level's index in `levels()` is its identity: the four original levels (M18) keep
indices 0 to 3 and their results, and the eight later ones follow, so a level index a
game saved stays valid.

A level is solved when the largest difference between the exact probabilities and the
target is at most the level's tolerance (`1e-6` on every noiseless level). The check
uses exact probabilities, never sampled counts, so a correct board cannot fail by
chance. **Measure** runs the placed circuit once with the seed in the seed field and
shows one outcome; it never decides a win. Outcomes are shown as bitstrings with the
highest qubit first; inside Q-Core qubit `q` is bit `q` of the outcome index.

### Noisy levels

The two levels of the Noise chapter put a depolarizing error after every gate (10% after
each one-qubit and each two-qubit gate). Their win check runs the board on the density
matrix with that noise model and reads its exact probabilities, so it is still a
deterministic check with no draws. The target is the noiseless one, and the level's
tolerance sits between the reference solution and the best circuit that is right
without noise but uses more gates:

| Level | Tolerance | Reference solution ends | A longer circuit, right without noise, ends |
|---|---|---|---|
| Fragile Bell | `0.045` | `0.025` from the target (`H`, `CX`) | `0.068` (`H`, `CX`, `Z`, `Z`) |
| Fragile GHZ | `0.08` | `0.06` (`H`, `CX`, `CX`) | `0.098` (the first `CX` built from `H`, `CZ`, `H`) |

So the shortest correct circuit wins and a correct but longer one loses. The gate budget
leaves room to build the longer one. On a noisy level the window adds a line naming the
error per gate and, under the bars, a fidelity floor: the fidelity to the same circuit
without noise is at least the product of `1 − p` over the placed gates. **Measure** on a
noisy level samples the level's density matrix with the given seed; the same seed gives
the same outcome.

## The GDScript surface

```gdscript
var puzzle := QCorePuzzle.new()
puzzle.load_level(2)                      # Bell
puzzle.place(0, 0, "H")                   # column, qubit, gate
puzzle.place(1, 0, "CX", 1)               # control 0, target 1
var result: Dictionary = puzzle.evaluate()
print(result["solved"], result["probabilities"])
print(puzzle.measure(7))                  # one outcome index, seed 7

for chapter in puzzle.chapters():         # {name, levels, indices}, in play order
	print(chapter["name"], chapter["indices"])
puzzle.load_level(10)                     # Fragile Bell
print(puzzle.level_info()["noise"])       # {"one_qubit": 0.1, "two_qubit": 0.1}

var session := QCoreSession.create(2, 7)  # null (and an engine error) on failure
session.apply_gate("H", PackedInt64Array([0]))
print(session.probabilities())

var rooms := QCoreSession.create(3, 7)    # where is the key? 50 %, 30 % or 20 %
rooms.prepare(PackedInt64Array([0, 1]), PackedFloat64Array([5, 3, 2]))
rooms.apply_gate("CX", PackedInt64Array([0, 2]))
print(rooms.correlation(0, 2))            # 1.0: qubit 2 always agrees with qubit 0
var preview := rooms.fork(1)              # look ahead; `rooms` stays as it is
preview.measure(0)
print(preview.probabilities())

var bytes := rooms.save()                 # a PackedByteArray, to store in a file
var later := QCoreSession.restore(bytes)  # null (and an engine error) if damaged
print(later.measure(0) == rooms.measure(0))  # true: the save holds the generator

var guards := QCoreSession.create_mixed(2, 7)  # at most 10 qubits
guards.prepare(PackedInt64Array([0]), PackedFloat64Array([7, 3]))
guards.apply_gate("CX", PackedInt64Array([0, 1]))
guards.fade(0, 0.5)                       # time passes: guard 0 is less certain
print(guards.probability(0))              # 0.4, on its way from 0.3 to 0.5
print(guards.probability(1), guards.correlation(0, 1))  # still 0.3; the link is 0.47
```

- `QCorePuzzle`: `level_count()`, `chapters()` (an `Array` of
  `{name, levels, indices}`: each chapter's level ids and their indices for
  `load_level`), `load_level(index)`, `level_info()` (index, id, name, qubits, columns,
  allowed gates, target, budget, tolerance, `chapter`, and `noise`: `{}` on a noiseless
  level, `{one_qubit, two_qubit}` on a noisy one), `place(column, qubit, gate, partner)`,
  `clear(column, qubit)`, `evaluate()` and `measure(seed)`.
- `QCoreSession`: `create(num_qubits, seed)`, `create_mixed(num_qubits, seed)` and
  `fade(qubit, amount)`, `apply_gate(name, qubits)`,
  `rotate(name, qubit, angle)`, `rotate_if(name, controls, qubit, angle)` (the turn only where
  every control is 1), `prepare(qubits, weights)` (odds for qubits in |0⟩;
  `reset` them first), `odds(qubits)` (read them back in the same order), `link(a, b, agreement)`, `correlation(a, b)`, `entanglement(a, b)` and
  `entanglement_with_rest(qubit)` (from 0 to 1, in any basis), `wave(qubits)`, `fork(seed)`, `save()` and
  `QCoreSession.restore(bytes)`, `measure(qubit)`, `reset(qubit)`, `probabilities()`, `probability(qubit)` and
  `amplitudes()` (real and imaginary parts in pairs), `is_mixed()`.
- `QCoreSessionPanel` (a script in the addon): `watch(session, names)` shows a session while the
  game runs, in a corner (`corner`) and at full or `compact` size.
- The puzzle's gates are `H`, `X`, `Z`, `S`, `T`, `CX` and `CZ`. A session also takes `Y`,
  `SDG`, `TDG` and `SWAP`, and the rotations `RX`, `RY`, `RZ` and `P` in radians.
- `fade` moves a qubit's odds towards 50 % and weakens its links; an `amount` of 1 forgets
  the qubit. It uses no random draw: the odds shown are the average over everything that
  may have happened, and `measure` draws from exactly those odds. Fading needs a session
  made with `create_mixed`, which keeps a density matrix: at most 10 qubits, no
  `amplitudes()`, and a save of 16 MiB at 10 qubits.
- A saved session holds its state and its generator, so repeating an action after a load
  gives the same outcome, and a save still loads after the game moves to a later Q-Core
  version. A `QCoreDirector` continues from its own `log()` with
  `QCoreDirector.from_log(text)`, but a log of another Q-Core version is refused: a game
  that uses the director should save between runs, or keep its Q-Core version.
- A call that can fail returns a `Dictionary` with an `error` key (and the engine logs
  the message), or the documented empty value; nothing panics into the engine.
- A seed is a 64-bit integer, and the same seed with the same placed circuit gives the
  same outcome, as for [`run` and sessions](circuits.md) everywhere else.

## Checking it

`examples/godot-puzzle/tests/headless_check.gd` loads all twelve levels through the
binding, places each reference solution and asserts that it solves the level. On each
noisy level it also places the pinned longer circuit and asserts that it loses, and
checks that `measure` with one seed gives the same outcome twice. It runs the scene's
handlers, the level list and the noise line without a window. The editor binary loads the
debug library, and the project needs one import first; Godot 4.8 aborts when that import
discovers a new extension, so list it beforehand. CI runs the same steps:

```bash
cargo build --manifest-path bindings/godot/Cargo.toml
mkdir -p examples/godot-puzzle/.godot
echo "res://qcore.gdextension" > examples/godot-puzzle/.godot/extension_list.cfg
godot --headless --path examples/godot-puzzle --import
godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd
```

What a script cannot check — the layout, the bar chart, the mouse flow — is the manual
checklist in the project's README. No person has played the window yet: the M26
play-test skipped it, so whether the Noise chapter reads to a player is unchecked.

## Limits

- Up to four qubits; noiseless levels run on the state vector, the two noisy levels on
  the density matrix with a depolarizing error after every gate.
- One puzzle with twelve levels in four chapters, and only depolarizing noise per gate:
  no idle errors, no readout errors, no rotation gates (`docs/game-noise.md`).
- Unplayed by a person; the headless check is the only evidence for the window.
- No Unity binding. Other engines can use the [C library](c.md), which has
  no circuit puzzle.
- Linux and Windows (x86-64) and Android (arm64, x86-64) only. On Windows only CI has run it, and
  on Android only automated checks: no person has played on either yet.

Next: [Making a game with QCoreSession](godot-games.md).
