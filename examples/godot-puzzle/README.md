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

- **Select a level** from the left sidebar (`Levels`), grouped by chapter in
  play order: *Basics*, *Entanglement*, *Interference*, *Noise*. The sidebar
  scrolls when the window is too short for all twelve.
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
  every change) compares exact probabilities against the level's target
  distribution. A level is solved when the largest absolute probability
  difference (`distance`) is at most the level's tolerance (`1e-6`, larger on
  noisy levels).
- **Noisy levels** (the *Noise* chapter): after every one-qubit gate the state
  depolarizes with probability 10 %, after every two-qubit gate likewise, so the
  bars cannot reach the target exactly and every extra gate costs. The win check
  still reads exact probabilities, now from the density matrix (no draws); the
  tolerance lies between the shortest solution and a circuit two gates longer.
  A line above the bars names the error per gate; the line under the bars gives
  a fidelity floor, the product of `(1 - p)` over the placed gates: the state's
  fidelity to the same circuit without noise is at least that.
- **Bitstring order:** Outcome labels in the bar chart and measurement readout
  show the **highest qubit first** (matching `qcore_rt::Counts`): for 2 qubits,
  qubit 0 is the rightmost bit, so `|01>` means `q0 = 1, q1 = 0` and `|10>` means
  `q0 = 0, q1 = 1`.
- **Measure (flavour, not judgement):** Enter an integer seed and click
  `Measure` to sample a single basis-state outcome from the placed circuit. The
  same seed and circuit always yield the same outcome; sampling never decides a
  win. On a noisy level the sample comes from the noisy state, so an outcome
  the target forbids can appear.

## Levels

| # | Id | Name | Qubits | Columns | Budget | Allowed gates | Expected target distribution |
|---|---|---|---|---|---|---|---|
| 1 | `flip` | Flip | 1 | 2 | 1 | `X` | `|0>`: `0.0`, `|1>`: `1.0` |
| 2 | `coin` | Coin | 1 | 2 | 1 | `H` | `|0>`: `0.5`, `|1>`: `0.5` |
| 3 | `bell` | Bell | 2 | 3 | 2 | `H`, `CX` | `|00>`: `0.5`, `|01>`: `0.0`, `|10>`: `0.0`, `|11>`: `0.5` |
| 4 | `interference` | Interference | 1 | 4 | 3 | `H`, `Z` | `|0>`: `0.0`, `|1>`: `1.0` (`H H` returns `|0>` and is a trap; `H Z H` solves it) |
| 5 | `two-coins` | Two Coins | 2 | 2 | 2 | `H` | uniform, `0.25` each |
| 6 | `anti-bell` | Anti-Bell | 2 | 4 | 4 | `H`, `X`, `CX` | `|01>`, `|10>`: `0.5` |
| 7 | `ghz` | GHZ | 3 | 4 | 4 | `H`, `CX` | `|000>`, `|111>`: `0.5` |
| 8 | `half-turns` | Half Turns | 1 | 5 | 5 | `H`, `S` | `|1>`: `1.0` (`S S = Z`) |
| 9 | `eighth-turns` | Eighth Turns | 1 | 6 | 6 | `H`, `T` | `|1>`: `1.0` (`T T T T = Z`) |
| 10 | `kickback` | Kickback | 2 | 4 | 6 | `X`, `H`, `CX` | `|11>`: `1.0` |
| 11 | `fragile-bell` | Fragile Bell (noisy) | 2 | 6 | 6 | `H`, `X`, `Z`, `CX` | `|00>`, `|11>`: `0.5`, tolerance `0.045` |
| 12 | `fragile-ghz` | Fragile GHZ (noisy) | 3 | 7 | 7 | `H`, `X`, `CX`, `CZ` | `|000>`, `|111>`: `0.5`, tolerance `0.08` |

Chapters (play order): *Basics* 1, 2, 5; *Entanglement* 3, 6, 7;
*Interference* 4, 8, 9, 10; *Noise* 11, 12.

## Headless verification

After building the extension, import the project and run the headless test
script (adjust the Godot binary path to your installation). The Godot editor
binary loads the `linux.debug` entry of `qcore.gdextension`, that is
`bindings/godot/target/debug/`, so build without `--release` first
(`cargo build --manifest-path bindings/godot/Cargo.toml`); an exported release
build loads `target/release/`:

```bash
mkdir -p examples/godot-puzzle/.godot
echo "res://qcore.gdextension" > examples/godot-puzzle/.godot/extension_list.cfg
godot --headless --path examples/godot-puzzle --import
godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd
```

Godot 4.8 aborts when the first import of a clean checkout discovers a new extension, so
the first two lines list it beforehand.

Expected exit code: `0`, with one `PASS:` line per check. The script verifies:
- All twelve levels load by index with the expected id, are unsolved when
  empty, and are solved by their reference solutions.
- `chapters()` names the four chapters in play order, lists every level exactly
  once, and agrees with `level_info().chapter`; `level_info().noise` is `{}` on
  noiseless levels and `{one_qubit: 0.1, two_qubit: 0.1}` on the two noisy ones.
- On `fragile-bell` and `fragile-ghz`, a circuit that is right without noise
  but two gates longer than the reference does not solve the level.
- On `fragile-bell`, `measure(seed)` is deterministic and samples the noisy
  state (some of 200 seeds give `|01>` or `|10>`, which a noiseless Bell pair
  never does).
- Invalid placements (out-of-range qubit, disallowed gate) return an `error`
  entry (Godot also logs expected `ERROR:` lines for these).
- `H H` does not solve `interference`.
- `QCoreSession.create(1, 1)` + `H` yields `[0.5, 0.5]` within `1e-12`.
- `QCorePuzzle.measure(seed)` is deterministic for the same seed.
- `guide/two_guards.gd` and `guide/two_ways.gd`, the examples of `docs/guide/godot-games.md`,
  print the lines in the `.expected.txt` file beside each.
- `scenes/main.tscn` loads, instantiates, and runs a frame without script errors;
  the noise line is hidden on *Bell* and shown on *Fragile Bell*, where `H` and
  `CX` give the fidelity floor `at least 81%` and the level is solved.

## Manual checklist (GUI)

Headless runs cannot inspect pixels or pointer interaction. Verify these by hand
in the Godot editor:

- [ ] Window opens cleanly at 1000x640 with no clipped labels, overlapping
      controls, or unreadable text.
- [ ] The level list shows the four chapter headings with their levels in play
      order, scrolls to reach *Noise*, and keeps the selected level in view.
- [ ] Switching between all twelve levels updates the level summary (with the
      chapter), allowed-gate palette, board dimensions, gate budget, and target
      bars; the 7-column, 3-qubit *Fragile GHZ* board fits the window with the
      Evaluate and Measure rows visible.
- [ ] On *Fragile Bell* and *Fragile GHZ* the amber noise line appears above the
      bars and the fidelity floor under them drops with every gate placed; on
      noiseless levels both are hidden.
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
