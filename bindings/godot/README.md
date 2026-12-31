# Q-Core Godot 4 Extension (`bindings/godot`)

Standalone Godot 4 GDExtension crate (`qcore-godot`, library `qcore_godot`)
built with [gdext](https://godot-rust.github.io/) (`godot` 0.5). It exposes
Q-Core's interactive `Session`, `qcore-game` circuit puzzle and
`qcore-director` stateful `Director` to GDScript as three `RefCounted` classes.

## Build and local checks

This crate keeps its own `[workspace]` and `Cargo.lock` so the root Q-Core
workspace builds without the `godot` dependency. It requires Rust 1.94 or
newer.

From the repository root:

```bash
# Release dynamic library for Godot (libqcore_godot.so / .dylib / qcore_godot.dll)
cargo build --release --manifest-path bindings/godot/Cargo.toml

# Godot-free parity and puzzle tests
cargo test --manifest-path bindings/godot/Cargo.toml

# Lint and formatting checks
cargo clippy --manifest-path bindings/godot/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/godot/Cargo.toml --check
```

The compiled dynamic library is written under
`bindings/godot/target/release/`.

`tests/platform_parity.rs` compares one script and two saves with results committed from Linux;
its header says how to rewrite them.

## Ready libraries

Each release has `qcore-godot-<version>.zip`: an `addons/qcore` folder with the release libraries
for Linux (glibc 2.28 or newer) and Windows, both x86-64, and Android, the guide's Godot pages and
the licences. Copy it into a project; no Rust is needed. The release workflow builds it. To build it by hand, set
`RUSTFLAGS="-C target-feature=+crt-static"` on Windows, so that players need no Visual C++
runtime, build on Linux in the `manylinux_2_28` image, build for Android as below, then:

```bash
python3 tools/package_godot_addon.py --linux libqcore_godot.so --windows qcore_godot.dll \
  --android-arm64 libqcore_godot.android.arm64.so --android-x86-64 libqcore_godot.android.x86_64.so
python3 tools/check_godot_addon.py --godot <Godot 4.8 binary> bindings/godot/target/qcore-godot-<version>.zip
```

## Android

Needs the Android NDK (r29 was used, the one Godot 4.8 names) and the two Rust targets. Installing the
NDK means accepting Google's SDK licence.

```bash
rustup target add aarch64-linux-android x86_64-linux-android
python3 tools/build_godot_android.py --ndk <NDK folder> --out libraries
```

This writes `libqcore_godot.android.arm64.so` for phones and `libqcore_godot.android.x86_64.so` for
emulators, for Android 7 (API 24) and newer, as Godot 4.8 asks, and aligned for memory pages of
16 KiB. There is no 32-bit build. With `--test` it also runs this crate's tests in the arm64 build, on
Android's C library, through `qemu-aarch64-static`: outcomes, director logs and saves must equal the
committed ones from Linux.

## Exposed GDScript classes

All three classes inherit from `RefCounted`, so Godot manages their lifetime. No
method panics across the FFI boundary:

- Methods returning `Dictionary` return `{}` (or the result keys) on success
  and `{"error": "<message>"}` on failure, and also log the error via
  `godot_error!`.
- Other methods log via `godot_error!` and return their documented empty or
  sentinel value (`null`, `false`, `-1.0`, `-1`, `NAN`, `""`, or an empty
  `Packed*Array`).
- GDScript `int` values are 64-bit signed; seeds are converted to Q-Core's
  `u64` by preserving their exact bit pattern (`seed as u64`). The same seed,
  gate sequence, and Q-Core version produce bit-for-bit identical results.

### `QCoreSession`

Thin wrapper around `qcore_rt::Session`.

| Method | Returns | Description |
|---|---|---|
| `QCoreSession.create(num_qubits: int, seed: int = 0)` | `QCoreSession` or `null` | Static constructor. Initializes `num_qubits` qubits in `\|0...0⟩`. Returns `null` on failure. |
| `QCoreSession.create_mixed(num_qubits: int, seed: int = 0)` | `QCoreSession` or `null` | A session whose qubits can `fade`, on at most 10 qubits. It keeps a density matrix, so `amplitudes()` is refused; everything else works as on `create`. Returns `null` on failure. |
| `fork(seed: int)` | `QCoreSession` | A copy to look ahead with: acting on it changes nothing in the original. It draws from a generator of its own, started at `seed`, so its measurements do not give away the original's. |
| `save()` | `PackedByteArray` | The session's state and generator as bytes, `16 * 2^n + 52` of them (`16 * 4^n + 52` for a mixed session), to write to a file. Repeating an action after `restore` gives the same outcome. Empty array on error. |
| `QCoreSession.restore(bytes: PackedByteArray)` | `QCoreSession` or `null` | A session continued from `save`. Loads in later Q-Core versions too. Returns `null` for damaged bytes. |
| `num_qubits()` | `int` | Number of qubits in the session. |
| `apply_gate(name: String, qubits: PackedInt64Array)` | `Dictionary` | Applies one of `H`, `X`, `Y`, `Z`, `S`, `SDG`, `T`, `TDG`, `CX`, `CZ`, `SWAP`. Returns `{}` or `{"error": ...}`. |
| `rotate(name: String, qubit: int, angle: float)` | `Dictionary` | Applies `RX`, `RY`, `RZ` or `P` with `angle` in radians. Returns `{}` or `{"error": ...}`. |
| `prepare(qubits: PackedInt64Array, weights: PackedFloat64Array)` | `Dictionary` | Gives `qubits` the odds `weights[i] / sum` for outcome `i`, where bit `j` of `i` is `qubits[j]`; weights left out are zero. The qubits must be in `\|0⟩`: `reset` them first. Returns `{}` or `{"error": ...}`. |
| `link(a: int, b: int, agreement: float)` | `Dictionary` | Links `b`, which must be in `\|0⟩`, to `a`: measuring both gives the same outcome in the share `agreement` of cases, whatever the odds of `a`, which stay. `1` links them fully, `0` makes them always differ, `0.5` leaves them unlinked. Returns `{}` or `{"error": ...}`. |
| `measure(qubit: int)` | `bool` | Measures `qubit` in the Z basis, collapsing the state. Returns `false` on error. |
| `reset(qubit: int)` | `Dictionary` | Resets `qubit` to `\|0⟩`. Returns `{}` or `{"error": ...}`. |
| `fade(qubit: int, amount: float)` | `Dictionary` | Makes `qubit` less certain by `amount` in `[0, 1]`: its odds move towards 50 % and its links weaken; `1` forgets it. The odds of the other qubits stay, and no random draw is used. Needs `create_mixed`. Returns `{}` or `{"error": ...}`. |
| `probabilities()` | `PackedFloat64Array` | Exact probabilities of all `2^n` basis states without collapsing; empty array on error. |
| `probability(qubit: int)` | `float` | Exact probability that measuring `qubit` gives `1` without collapsing; `-1.0` on error. |
| `odds(qubits: PackedInt64Array)` | `PackedFloat64Array` | Exact probabilities of the `2^k` outcomes on `qubits` without collapsing: entry `i` has bit `j` on `qubits[j]` (same order as `prepare`); empty array on error. |
| `correlation(a: int, b: int)` | `float` | Correlation of the outcomes of `a` and `b` without collapsing: `1` if they always agree, `-1` if they always differ, `0` if one tells nothing about the other or either is certain. Entangled qubits can show `0` too, for example after `CZ` on two qubits that got `H`. `NAN` on error. |
| `wave(qubits: PackedInt64Array)` | `Vector2` | How the way in which `qubits[0]` is `1` stands to the way in which it is `0`, without collapsing. `length()` is how strongly the two interfere, from `0` to `1`; `angle()` is how far the `1` way is ahead, in radians: `0` adds up, `PI` cancels. Several qubits are read as one linked thing whose two ways differ on every one of them. `(1 + x) / 2` is the probability of `0` once the ways meet: `H` on a single qubit, or on `qubits[0]` between the `CX` gates that unlink and link the others. A `Vector2` holds about seven digits. `Vector2(NAN, NAN)` on error. |
| `amplitudes()` | `PackedFloat64Array` | State amplitudes as `2 * 2^n` interleaved `(re, im)` pairs without collapsing; empty array on error. |

### `QCorePuzzle`

Thin wrapper around `qcore-game`'s campaign of twelve built-in levels in four
chapters (*Basics*, *Entanglement*, *Interference*, *Noise*); the last two
levels are noisy. Construct with `QCorePuzzle.create()` or
`QCorePuzzle.new()`; it starts on level `0`.

| Method | Returns | Description |
|---|---|---|
| `QCorePuzzle.create()` | `QCorePuzzle` | Static constructor initialized on level `0`. (`QCorePuzzle.new()` is also available.) |
| `level_count()` | `int` | Number of built-in levels (`12`). |
| `chapters()` | `Array` | The chapters in play order, each `{"name": String, "levels": PackedStringArray, "indices": PackedInt64Array}`: level ids and their indices for `load_level`. Empty array on error. |
| `load_level(index: int)` | `Dictionary` | Loads level `index` with an empty board. Returns `{}` or `{"error": ...}`. |
| `level_info()` | `Dictionary` | Metadata for the current level: `index` (`int`), `id` (`String`), `name` (`String`), `qubits` (`int`), `columns` (`int`), `allowed_gates` (`PackedStringArray`), `target` (`PackedFloat64Array`), `budget` (`int`), `tolerance` (`float`), `chapter` (`String`), `noise` (`Dictionary`: `{}` on a noiseless level, `{"one_qubit": float, "two_qubit": float}` on a noisy one, the depolarizing probability after every gate of that size). |
| `place(column: int, qubit: int, gate_name: String, partner_qubit: int = -1)` | `Dictionary` | Places a gate on the board. Pass `-1` (or omit) for single-qubit gates, and the target qubit index for `CX` / `CZ`. Returns `{}` or `{"error": ...}`. |
| `clear(column: int, qubit: int)` | `Dictionary` | Clears `(column, qubit)` and, for two-qubit gates, its partner slot. Returns `{}` or `{"error": ...}`. |
| `evaluate()` | `Dictionary` | Exact win check on a fresh session (the density matrix with the level's gate errors on a noisy level): `{"probabilities": PackedFloat64Array, "distance": float, "solved": bool}`, or `{"error": ...}` on error. |
| `measure(seed: int = 0)` | `int` | Runs the placed circuit on a fresh session seeded with `seed`, measures qubits `0..n-1`, and returns the outcome index (`-1` on error). On a noisy level the session is the level's density matrix, so outcomes show the noise. |

### `QCoreDirector`

Thin wrapper around `qcore_director::Director` for keyed enemy intent, pack
correlation, world generation, loot rolls and versioned replay logs. Construct
with `QCoreDirector.create(seed)`.

| Method | Returns | Description |
|---|---|---|
| `QCoreDirector.create(seed: int = 0)` | `QCoreDirector` or `null` | Static constructor for `seed` (converted to `u64` by bit pattern). |
| `QCoreDirector.from_log(text: String)` | `QCoreDirector` or `null` | A director continued from the text of `log()`, after checking it as `replay` does. A log of another Q-Core version is refused. |
| `run_seed()` | `int` | Run seed this director was created with (exact 64-bit pattern). |
| `log()` | `String` | Versioned replay log as `\n`-terminated lines. |
| `stream_seed(key: String)` | `int` | Seed of stream `key` for this run (exact 64-bit pattern), from `qcore_director::stream_seed`; writes no log line. Seeds game-side generators such as a map. |
| `set_disposition(key: String, weights: PackedFloat64Array)` | `Dictionary` | Sets the 4 base intent weights `[Patrol, Chase, Flee, Ambush]` for `key`. Returns `{}` or `{"error": ...}`. |
| `set_decoherence(key: String, d: float)` | `Dictionary` | Sets `key`'s decoherence strength `d` in `[0, 1]`: later decisions of `key`, alone or in a pack, draw from `(1 − d)·P + d/4`; `0` (the default) changes nothing. Logged for replay. Returns `{}` or `{"error": ...}`. |
| `decoherence(key: String)` | `float` | `key`'s decoherence strength (`0.0` when unset); writes no log line. |
| `push_event(key: String, kind: String, magnitude: float)` | `Dictionary` | Queues an event (`NoiseHeard`, `PlayerNear`, `Damaged`, `AllyDown`, `PlayerGone`) on `key`. Returns `{}` or `{"error": ...}`. |
| `intent_distribution(key: String)` | `PackedFloat64Array` | Exact `[Patrol, Chase, Flee, Ambush]` probabilities a decision of `key` draws from (decoherence included), without draining events or logging; empty array on error. |
| `decide(key: String)` | `String` | Samples an intent (`"Patrol"`, `"Chase"`, `"Flee"`, `"Ambush"`), drains `key`'s events and logs; `""` on error. |
| `decide_pack(pack_key: String, member_keys: PackedStringArray, strength: float)` | `PackedStringArray` | Samples correlated intents for `member_keys` at coupling `strength`, draining member events; empty array on error. |
| `generate_world(key: String, factors: Array, links: Array)` | `Dictionary` | Generates a world from factor dicts `{"name", "prior"}` and link dicts `{"from", "to", "strength"}`. Returns `{name: bool, ...}` or `{"error": ...}`. |
| `roll_loot(key: String, names: PackedStringArray, weights: PackedFloat64Array, luck: float)` | `Dictionary` | Rolls an item from parallel `names` and `weights` at `luck`. Returns `{"index": int, "name": String}` or `{"error": ...}`. |
| `QCoreDirector.replay(text: String)` | `Dictionary` | Static log verifier. Returns `{"lines": int, "decisions": int}` on success, or `{"error": String}` (plus `"line": int` when known) on failure. |

## Bit-order convention

Q-Core uses little-endian basis indexing everywhere: **qubit `q` is bit `q`**
of a basis-state outcome index (so `probabilities()[k]` and the `k`-th
`(re, im)` pair in `amplitudes()` correspond to qubit `q` having bit
`(k >> q) & 1`). When displaying an outcome index as a bitstring to players,
show the **highest qubit first** (for example, on two qubits, index `1` has
`q0 = 1, q1 = 0` and displays as `"01"`, while index `2` has `q0 = 0, q1 = 1`
and displays as `"10"`), matching `qcore_rt::Counts`.

## License note (`godot` crate — MPL-2.0)

Q-Core itself is dual-licensed under **MIT OR Apache-2.0**. The `godot` crate
(`gdext`) used by this binding is licensed under the **Mozilla Public License
2.0 (MPL-2.0)**.

- `godot` is a dependency of `bindings/godot` **only**; the root workspace and
  all `crates/*` packages have no MPL-2.0 dependency.
- MPL-2.0 is a file-level copyleft license: using `godot` as an unmodified
  dependency does not change the license of Q-Core's source files.
- Distributed binaries built from `bindings/godot` that statically link the
  `godot` crate must retain the MPL-2.0 notice for the `godot` crate's files.

## Only checkable in the Godot editor

Automated `cargo test` runs cover only the Godot-free `qcore_godot::core`
module (bit-for-bit parity with `qcore_rt::Session`, the twelve built-in puzzle
levels and their chapters, noisy `measure` against a density-matrix session,
determinism, and error paths). The following require a Godot 4 editor
or runtime and are not exercised by Rust tests:

- Loading the compiled dynamic library (`libqcore_godot.*`) through a
  `.gdextension` configuration file and verifying engine compatibility
  (`compatibility_minimum`).
- Registering `QCoreSession`, `QCorePuzzle` and `QCoreDirector` with Godot's
  ClassDB and calling every `#[func]` method, optional default argument,
  `Packed*Array` conversion, and `Dictionary` return value from GDScript.
- Error logging via `godot_error!` and `null` returns from
  `QCoreSession.create` inside the Godot editor console.
- Reference-counting teardown (`RefCounted`) across GDScript object lifetimes.
