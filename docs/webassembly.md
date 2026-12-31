# WebAssembly binding and a browser dungeon (M32): design record

**Status:** approved by the owner (#504) with the proposed answer to each open point
(recorded at the end). The check of the Godot web export succeeded, and the owner chose it
for the game (decision 6). That replaces D4 and parts of D3, D5 and D6, as marked there.

**Goal.** Q-Core runs in a browser, and a person can play a game built on it with
nothing to install. M32 adds `bindings/wasm`, a JavaScript module over the `Session`
and `Director` operations that the Godot and C bindings already offer, and a browser version
of the dungeon (`docs/dungeon.md`), exported from the Godot project.

**Why now.** The games have been tried only on Linux, by one person, and each needs a Rust
build and Godot. WebAssembly was kept out of M18, M26 and M31 as scope, not for a technical
reason on record.

**Out of scope.** Threads and SIMD in WebAssembly; the circuit puzzle; OpenQASM input;
`run` and `Counts`; noise models beyond the director's own decoherence, and the other
engines; gradients and optimizers; an npm package; a web export of the puzzle project;
Unity; touch controls; any change to the IR, the backends, the director or the existing
bindings.

## What was tried

A throwaway crate outside the repository, over the crates of v0.22.0 (`51e0c05`), with Rust
1.100.1 on Linux x86-64. The module ran in Node 22.24.0, with no imports; no browser was tried.

| Question | Result |
|---|---|
| Do the crates compile for `wasm32-unknown-unknown`? | Yes, all seven, with no source change |
| Does `bindings/c` compile for it? | No. It refuses `panic = "abort"`, which is what this target uses (`docs/c-abi.md` D5) |
| How large is a module? | 1 041 590 bytes, 275 283 with `gzip -9`. It holds the session, the director, the puzzle and the QFT, without `wasm-opt` or size settings |
| Do director decisions equal the native ones? | Yes: 2000 seeds, 81 decisions each (intents, packs, worlds, loot), and every log is the same text. A native log replays in WebAssembly |
| Do samples and measurements? | Yes: 2000 seeds of one 8-qubit circuit, 64 samples and 8 measurements each |
| Do amplitudes and probabilities? | Yes, bit for bit, for one 10-qubit circuit with 1024 amplitudes and for the solved boards of the twelve puzzle levels |
| Do the mathematics functions? | **No.** Of 100 000 random inputs each, the bits differ for `sin` 3.3 %, `cos` 3.2 %, `asin` 6.0 %, `atan2` 17.1 %, `exp` 10.0 %, `ln` 7.1 % |
| Which state vectors can it allocate? | 24 and 26 qubits work. 27, 28 and 30 trap (`unreachable`); 31 is refused with an error |

Time for a layer of rotations, a QFT and one measurement, in ms. One run each, so only the
order of magnitude counts:

| Qubits | Native, all cores | Native, one thread | WebAssembly | Module memory |
|---:|---:|---:|---:|---:|
| 14 | 2.4 | 1.1 | 1.4 | 1.4 MiB |
| 16 | 5.8 | 10.8 | 11.8 | 2.2 MiB |
| 18 | 16.3 | 28.4 | 27.1 | 5.3 MiB |
| 20 | 25.6 | 105.3 | 128.2 | 17.3 MiB |
| 22 | 169.4 | 791.1 | 935.0 | 65.6 MiB |

WebAssembly runs at about the speed of one native thread. The dungeon's largest world has 6
factors, one qubit each.

From the source:

- **Threads.** `rayon-core` 1.13.0 falls back to the current thread when the platform cannot
  start one (`registry.rs`). The runs from 16 qubits up, where the kernels turn parallel,
  finished. By the project's invariant the thread count changes no result.
- **SIMD.** The AVX2 wrappers are compiled only for `x86_64`; other targets take the scalar
  loops, which by the same invariant give the same bits.
- **Memory.** `usize` has 32 bits, and one Rust allocation must stay below 2 GiB. A state of
  27 qubits is exactly 2 GiB, so from there to its limit of 30 `Session::new` traps instead
  of returning an error, as measured above. D2's limit keeps callers away from it.
- **`Session::sample`** refuses MPS and stabilizer sessions above `usize::BITS` qubits: 32
  here, 64 natively. Neither engine is exposed.

## D1. The crate

`bindings/wasm`, package `qcore-wasm`, `crate-type = ["cdylib", "rlib"]`, with its own
`[workspace]` table and a committed `Cargo.lock`, like the other bindings. It calls
`qcore-ir`, `qcore-sim`, `qcore-rt` and `qcore-director` directly.

The JavaScript side comes from **`wasm-bindgen`** (owner decision 2). It generates the classes,
the string and array copies and TypeScript types, and the crate itself carries
`#![forbid(unsafe_code)]`. The
alternative, exported C-style functions with hand-written JavaScript, adds no dependency but
needs a third exception for `unsafe` in `docs/DESIGN.md`.

The `wasm-bindgen` command-line tool must have the same version as the crate, so both are
pinned. Its `web` target writes a plain ES module: no bundler and no `package.json`.

## D2. The surface

Two classes, with the operations of `docs/c-abi.md` D3:

- **`Session`**: `new(numQubits, seed)`, `numQubits`, `applyGate`, `measure`, `reset`,
  `probability`, `probabilities`, `amplitudes`.
- **`Director`**: `new(runSeed)`, `runSeed`, `streamSeed`, `setDisposition`,
  `setDecoherence`, `decoherence`, `pushEvent`, `intentDistribution`, `decide`,
  `decidePack`, `generateWorld`, `rollLoot`, `log`, and the static `replay`.

Rules:

- **Seeds are `BigInt`.** A JavaScript number holds integers exactly only up to 2^53, so a
  number would silently change some seeds.
- **Names, not codes,** for gates, events and intents, as in Godot. JavaScript has no
  constants checked at compile time, and the TypeScript types can list the names.
- **At most 20 qubits**, as in the C binding.
- **Nothing is converted.** With typed parameters JavaScript would turn `-1` into qubit
  4294967295, `null` into a magnitude of 0 and `2n ** 64n` into the seed 0. Every argument
  therefore arrives as a plain value and is checked: type, whole number, range.
- **`generateWorld` returns a `Map`** from factor name to boolean, in the order given. An
  object would lose a factor named `__proto__`. `rollLoot` takes weights and returns an
  index, as in C; `measure` returns 0 or 1.
- **Errors are thrown** as `Error` with a `code` property that uses the names of
  `docs/c-abi.md` D4, without the ones about pointers, buffers and panics. A refused call
  leaves the object as it was.
- **A panic is a trap.** With `panic = "abort"` it cannot be caught inside the module, and
  the instance must not be used again. The page shows an error and asks for a reload. The
  replay log lives in the module, so the game keeps its seed and inputs outside it.
- **Memory.** Objects are freed with `free()`. Returned arrays are copies.

## D3. Which game

| Option | Work | For | Against |
|---|---|---|---|
| **A. Dungeon, rules rewritten in JavaScript** | about 1050 lines of GDScript rules and 400 of view to redo | the game the owner has played and tuned; shows the director at work | the rules exist twice |
| B. Circuit puzzle | a view only: the rules are in `qcore-game` | least work | the owner skipped it as a game nobody would play (`docs/game-noise.md`) |
| C. Godot web export | no second copy of the rules | same game, same code | needs `gdext`'s WebAssembly support and an Emscripten toolchain; not tried |

*First decided: A*, after a short check of C (owner decision 1). The goal is a person who
plays, which rules out B.

*Decided after the check: C* (owner decision 6).

**The check.** Godot 4.8, Emscripten 6.0.12, Rust nightly 2026-12-25 and `gdext` at
`0d0db0a`, in Chromium on Linux:

| Question | Result |
|---|---|
| Does the extension compile? | Not with `gdext` 0.5.6, which stops on an alignment assertion (godot-rust/gdext#1731). With the fix from its main branch, yes, with no change to Q-Core |
| Does the game run? | Yes: a run of 116 turns from floor 1 to the win, saving, the replay check and the tamper demo |
| Is it the same game? | Yes, on three runs of seed 12 (12, 96 and 116 turns): the run files equal the desktop build's byte for byte |
| How large is the page? | 41 MB, 11 MB with `gzip -9`. Godot is 36 MB of it, the extension 1.3 MB (0.4 MB) |
| Threads? | None. The export is single-threaded, so the server needs no special headers |

Not tried: Firefox, Safari and phones.

**The build.** `bindings/godot-web` links `bindings/godot` as a WebAssembly side module. It
has its own lock file, a pinned nightly and the pinned `gdext` commit, so the desktop build
keeps stable Rust and the released `gdext`. `tools/export_dungeon_web.py` builds it, fetches
the export template and writes the page.

**The price.** The page is about 40 times the size of `bindings/wasm`, and cannot be opened
with a double click (D6). Its toolchain is experimental: `gdext` says so of its WebAssembly
support, and past nightlies have broken it. Hence the pins.

`bindings/wasm` stays as it is, for pages and Node programs without Godot.

## D4. The rules are the same, the maps are not (withdrawn)

*Withdrawn with owner decision 6.* The web game is the Godot game: the same seed gives the
same map, and run files are interchangeable between builds of the same Godot and Q-Core
versions. The text below describes the JavaScript version that was not built.

- Enemies, items, events, magnitudes, factors and pack strengths take the values of dungeon
  rules 3. Stream keys are the same.
- The Godot game places rooms and spawns with Godot's `RandomNumberGenerator`. The web game
  uses a small generator of its own, seeded from `streamSeed` with the same keys. **The same
  seed therefore gives another map**, other fights and another log.
- Run files get their own header, `web-dungeon-run 1`, so that neither game accepts the
  other's file and fails later with a confusing cause.
- Copying Godot's generator bit for bit would make files interchangeable, but would tie the
  page to one Godot version's internals. It stays out.

## D5. Determinism

**Within one build of the module.** WebAssembly fixes the result of every `f64` operation
except the bit pattern of NaN, and the mathematics functions are compiled into the module
instead of coming from the browser. The same `.wasm` file should therefore give the same
bits in every browser.

**Against the native build.** Equal bits are not promised. The mathematics functions come
from the platform's library natively and from Rust's own port in WebAssembly, and they do
differ (see "What was tried"); `docs/cma-es.md` already limits its promise for this reason.
The equal amplitudes measured above belong to the angles of those circuits, not to every
circuit. The random generator uses integers only and is the same everywhere.

A sampled decision changes only when a draw falls between two cumulative probabilities that
differ by rounding, of the order of 1e-16 per draw. None of the 162 000 decisions compared
changed, which fits that estimate but does not prove that none ever will.

*Promise* (owner decision 3): equal bits for one build of the module; equal decisions between native
and WebAssembly on the committed test script, checked in CI, and no claim beyond it.

## D6. Publishing

A page needs a host. This milestone builds and tests everything and attaches the built page
to the GitHub release as an archive (owner decision 4). GitHub Pages is decided once the
owner has played it locally. Pages makes the game public under the owner's account
and needs a deployment workflow with write permissions beyond today's `contents: read`.

Browsers refuse to load modules and `.wasm` files from a page opened from disk. The first
plan was one HTML file with everything inside it. With a Godot export of 41 MB (D3) the
archive holds the exported files instead, with the one command that serves them locally
(owner decision 6).

The page loads nothing from other hosts, sends nothing and has no analytics.

## Tests (implementation)

- **Parity.** One script over `Session` and `Director` runs natively and in Node. Decisions,
  measurements and director logs must be equal; amplitudes and probabilities agree within
  `1e-12`. A native log must replay in WebAssembly and the reverse.
- **Refusals.** An unknown name, a wrong count, a qubit out of range, 21 qubits, a number
  where a `BigInt` belongs and a tampered log each give their code, and the object then
  continues as if the call had not been made.
- **Game rules.** They are the Godot project's, covered by its headless check.
- **Browser.** The page loads and plays in Chromium and in Firefox, and a run saved in the
  browser equals the desktop build's for the same seed and inputs. By hand unless the owner
  wants a browser in CI.
- **Mutation checks** of the binding. Each must fail a test: a seed passed through a number;
  two event names swapped; `probabilities` reversed.
- **Play-test.** The owner plays three runs, and one person who has not seen the project
  plays one from the archive.

The existing workspace checks run unchanged.

## Delivery

1. This record and the M32 row in `docs/DESIGN.md`.
2. `bindings/wasm` with the surface of D2 and the parity and refusal tests; layout and
   verification lines in `README.md` and `AGENTS.md`.
3. The web build of the Godot extension and the script that exports the dungeon, after the
   short check of option C.
4. The release archive, Firefox, the play-tests, the guide page and a minor release.

The CI job for the binding comes with step 2 (owner decision 5).

## Delivery record

**Step 2, the binding (#506).**

- The surface is that of D2, plus `version()`. The package is 1.1 MB of WebAssembly, 261 kB
  with `gzip -9`, and 24 kB of JavaScript.
- `wasm-bindgen` brings `js-sys` with it; both are dependencies of `bindings/wasm` only.
- The parity script covers registers of 1, 3 and 17 qubits, 64 seeds of a Bell pair, and 12
  floors of director calls. Refused calls run before every step of a second script, which
  must end like an undisturbed one.
- **Mutation checks.** 15 mutations of the binding each fail a test: the three named under
  "Tests (implementation)" that concern it, and twelve more (the seed's range unchecked,
  fractions accepted, an index that wraps at 2^32, 30 qubits allowed, real and imaginary
  parts swapped, the ends of a link swapped, the replay line off by one, a refused `measure`
  that draws, `null` links accepted, the luck negated, the pack strength and the decoherence
  ignored).
- A call on a freed object throws `wasm-bindgen`'s own error, which has no `code`.

**Step 3, the web export (#508).**

- `bindings/godot-web` and `tools/export_dungeon_web.py`, as described in D3. The desktop
  binding and the game's scripts are unchanged; the project gained the library's web paths and
  an export preset.
- The exported page was played in Chromium: the winning run of seed 12 again equals the
  desktop build's run file.
- No CI job builds the web export yet.

**Step 4, the release archive and the guide page (#510).** Released as v0.23.0 (#524). The
owner has played the page; a play-test by a new player is still open.

- `tools/export_dungeon_web.py` also writes `qcore-dungeon-web-<version>.zip` (11 MB) and its
  SHA-256 sum: the page, a `README.txt` for players with the server command, and the licences
  of Godot, `gdext`, the Rust crates and the standard library, read from the sources the page
  was built from. The release workflow does not build it; it is attached by hand.
- The build replaces this machine's directories in the panic messages, and the script refuses
  a module that still holds the home directory.
- The guide page is `docs/guide/web.md`. Its example, `bindings/wasm/examples/director.mjs`,
  runs in the binding's tests.
- Unpacked and served with the command in its `README.txt`, the archive was played in Chromium
  and in Firefox 153 (headless), on Linux: the winning run of seed 12 again equals the desktop
  build's run file in both. In Firefox the replay check, the tamper demo and a saved run that
  outlives a reload were checked too, and the page asked no other host for anything.
- Firefox warns that the page uses WebAssembly's older exception instructions, which it calls
  deprecated. They come with Godot's template and Emscripten's settings.
- In a page 1024 pixels wide the side panel cuts its longest lines.

## After M33: the session a game needs (#530)

`Session` follows the Godot class of M33 (`docs/game-session.md`): `rotate`, `prepare`, `link`, `fade`,
`odds`, `correlation`, `wave`, `fork`, `save`, the static `mixed` and `restore`, and four more gates.
`Director.fromLog` continues a director. The logic is `qcore_director::register`, shared with the
other bindings.

- `wave` returns `{ x, y }`. `save` returns a `Uint8Array`, and `restore` takes nothing else.
- `QCORE_SAVE_FORMAT` is the code for damaged bytes, as in C. A save longer than one of 20 qubits is
  refused before it is copied into the module, since a failed allocation traps.
- The parity script covers pure and mixed sessions, and a native save goes through the module and back
  bit for bit.

## After M33: turns under a condition (#540)

`Session.rotateIf(rotation, controls, qubit, angle)` is `qcore_director::register::rotate_if`, as
in the other bindings (`docs/game-session.md`).

## After M33: how entangled two things are (#542)

`Session.entanglement(a, b)` and `Session.entanglementWithRest(qubit)` are
`qcore_director::register::entanglement` and `entanglement_with_rest`; the second throws
`QCORE_ENGINE_ERROR` on a mixed session.

## Owner decisions (2026-12-25)

The owner took the proposed answer to the first five points. The sixth followed the check in
D3.

1. **Game** (D3). (a) the dungeon in JavaScript; (b) the circuit puzzle; (c) the Godot web
   export, if a check shows that it works. *Decided: (a), after a short check of (c).*
2. **JavaScript layer** (D1). (a) `wasm-bindgen`, a pinned dependency and tool; (b)
   hand-written, with another `unsafe` exception. *Decided: (a).*
3. **Promise on results** (D5). (a) one build of the module, plus tested parity of decisions
   with native; (b) one build only. *Decided: (a).*
4. **Hosting** (D6). (a) a release archive now and GitHub Pages as a later decision; (b)
   Pages in this milestone. *Decided: (a).*
5. **CI.** A `wasm` job in `ci.yml`, with the `wasm-bindgen` tool pinned to a SHA-256 sum.
   *Decided: yes,* with step 2.
6. **Game, after the check** (D3). (a) the Godot web export, one copy of the rules, served from
   a web server; (b) the rules rewritten in JavaScript, a small page. *Decided: (a).* It
   replaces decision 1, and the single HTML file planned in D6.
