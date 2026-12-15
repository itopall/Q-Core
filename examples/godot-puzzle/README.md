# Q-Core Circuit Puzzle (Godot 4 example)

Playable Godot 4 circuit puzzle built on the Rust GDExtension in
[`bindings/godot`](../../bindings/godot) (`QCorePuzzle` and `QCoreSession`).

> **API compatibility note:** The `bindings/godot` extension (`gdext` / `godot`
> 0.5) is compiled against the Godot 4.6 GDExtension API and loads cleanly in
> Godot 4.8 (or later).

## Prerequisites and build

1. Build the release GDExtension library from the repository root (requires Rust
   1.94 or newer):

   ```bash
   cargo build --release --manifest-path bindings/godot/Cargo.toml
   ```

   `qcore.gdextension` points directly at `bindings/godot/target/{debug,release}/`,
   so no files need to be copied.

2. Open `examples/godot-puzzle/project.godot` in **Godot 4.8** (or later) and
   run the main scene (`scenes/main.tscn`).

## How to play

- **Select a level** from the left sidebar (`Levels`).
- **Pick a gate** from `Allowed Gates` (only the gates allowed by the current
  level are shown).
- **Place gates** on the circuit board grid (columns run left to right; qubit
  `q0` is at the bottom):
  - Single-qubit gates (`H`, `X`, `Z`, `S`, `T`): click an empty slot.
  - Two-qubit gates (`CX`, `CZ`): click an empty slot for the **control** qubit,
    then click another empty qubit in the **same column** for the **target**
    qubit (click the control slot again to cancel).
  - Click any occupied slot to **clear** it (clearing either end of a two-qubit
    gate clears both ends).
- **Gate budget** is enforced per level and shown above the board. Placement
  errors (out of budget, invalid target column, etc.) appear below the board.
- **Win check (exact probabilities):** `Evaluate` (also updated automatically on
  every change) compares exact state-vector probabilities against the level's
  target distribution. A level is solved when the largest absolute probability
  difference (`distance`) is at most the level's tolerance (`1e-6`).
- **Bitstring order:** Outcome labels in the bar chart and measurement readout
  show the **highest qubit first** (matching `qcore_rt::Counts`): for 2 qubits,
  qubit 0 is the rightmost bit, so `|01>` means `q0 = 1, q1 = 0` and `|10>` means
  `q0 = 0, q1 = 1`.
- **Measure (flavour, not judgement):** Enter an integer seed and click
  `Measure` to sample a single basis-state outcome from the placed circuit. The
  same seed and circuit always yield the same outcome; sampling never decides a
  win.

## Levels

| # | Id | Name | Qubits | Columns | Budget | Allowed gates | Expected target distribution |
|---|---|---|---|---|---|---|---|
| 1 | `flip` | Flip | 1 | 2 | 1 | `X` | `|0>`: `0.0`, `|1>`: `1.0` |
| 2 | `coin` | Coin | 1 | 2 | 1 | `H` | `|0>`: `0.5`, `|1>`: `0.5` |
| 3 | `bell` | Bell | 2 | 3 | 2 | `H`, `CX` | `|00>`: `0.5`, `|01>`: `0.0`, `|10>`: `0.0`, `|11>`: `0.5` |
| 4 | `interference` | Interference | 1 | 4 | 3 | `H`, `Z` | `|0>`: `0.0`, `|1>`: `1.0` (`H H` returns `|0>` and is a trap; `H Z H` solves it) |

## Headless verification

After building the release extension, import the project and run the headless
test script (adjust the Godot binary path to your installation):

```bash
godot --headless --path examples/godot-puzzle --import
godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd
```

Expected exit code: `0`, with one `PASS:` line per check. The script verifies:
- All four levels load in order (`flip`, `coin`, `bell`, `interference`), are
  unsolved when empty, and are solved by their reference solutions.
- Invalid placements (out-of-range qubit, disallowed gate) return an `error`
  entry (Godot also logs expected `ERROR:` lines for these).
- `H H` does not solve `interference`.
- `QCoreSession.create(1, 1)` + `H` yields `[0.5, 0.5]` within `1e-12`.
- `QCorePuzzle.measure(seed)` is deterministic for the same seed.
- `scenes/main.tscn` loads, instantiates, and runs a frame without script errors.

## Manual checklist (GUI)

Headless runs cannot inspect pixels or pointer interaction. Verify these by hand
in the Godot editor:

- [ ] Window opens cleanly at 1000x640 with no clipped labels, overlapping
      controls, or unreadable text.
- [ ] Switching between all four levels updates the level summary, allowed-gate
      palette, board dimensions, gate budget, and target bars.
- [ ] Clicking empty slots places single-qubit gates (`X`, `H`, `Z`); clicking
      occupied slots clears them and restores gate budget.
- [ ] On **Bell**, placing `CX` highlights the control slot on the first click
      and completes the gate (`CX ctl->q1` / `CX tgt<-q0`) on the second click
      in the same column; clearing either end clears both slots.
- [ ] Exceeding the gate budget or clicking a second qubit in a different column
      displays an error message below the board without crashing.
- [ ] The probability bar chart visually aligns `Actual` and `Target` bars for
      every bitstring (`|0>`, `|1>`, `|00>`..`|11>`) and updates immediately when
      gates are placed or cleared.
- [ ] Solving each level flips the status line to green `SOLVED` with distance
      near `0.000000`.
- [ ] Entering an integer seed and clicking `Measure` displays a bitstring
      outcome that repeats identically for the same seed; entering a non-integer
      shows a validation error.
