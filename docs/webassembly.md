# WebAssembly binding and a browser dungeon (M32): design record

**Status:** approved by the owner (#504) with the proposed answer to each open point
(recorded at the end).

**Goal.** Q-Core runs in a browser, and a person can play a game built on it with
nothing to install. M32 adds `bindings/wasm`, a JavaScript module over the `Session`
and `Director` operations that the Godot and C bindings already offer, and
`examples/web-dungeon`, a browser version of the dungeon (`docs/dungeon.md`).

**Why now.** The games have been tried only on Linux, by one person, and each needs a Rust
build and Godot. WebAssembly was kept out of M18, M26 and M31 as scope, not for a technical
reason on record.

**Out of scope.** Threads and SIMD in WebAssembly; the circuit puzzle; OpenQASM input;
`run` and `Counts`; noise models beyond the director's own decoherence, and the other
engines; gradients and optimizers; an npm package; a web export of the Godot projects,
apart from the short check in D3; Unity; touch controls; run files exchanged with the Godot dungeon (D4); any change to the
IR, the backends, the director or the existing bindings.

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

*Decided: A* (owner decision 1). The goal is a person who plays, which rules out B. C gets a
short check before step 3 starts, because it would remove the duplicate; it was not tried here.

The rules are plain JavaScript modules with no page access, split from the view as in
`docs/dungeon.md` D2, so that Node can test them. The view is one page with a canvas. No
framework and no asset files.

## D4. The rules are the same, the maps are not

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
bits in every browser. The page must not use `Math.random`, the clock, or `Math.sin` and its
relatives in the rules.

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

Browsers refuse to load modules and `.wasm` files from a page opened from disk, so the
archive holds one HTML file with the scripts and the module inside it. Step 4 checks that it
opens with a double click; this was not tried.

The page loads nothing from other hosts, sends nothing and has no analytics.

## Tests (implementation)

- **Parity.** One script over `Session` and `Director` runs natively and in Node. Decisions,
  measurements and director logs must be equal; amplitudes and probabilities agree within
  `1e-12`. A native log must replay in WebAssembly and the reverse.
- **Refusals.** An unknown name, a wrong count, a qubit out of range, 21 qubits, a number
  where a `BigInt` belongs and a tampered log each give their code, and the object then
  continues as if the call had not been made.
- **Game rules in Node.** The checks of `docs/dungeon.md` D7: the same seed and inputs give
  the same log twice, another seed gives another log, a tampered log is refused at its line,
  and scripted runs reach a win and a loss.
- **Browser.** The page loads and plays one turn in Chromium and in Firefox. By hand unless
  the owner wants a browser in CI.
- **Mutation checks.** Each must fail a test: a seed passed through a number; two event names
  swapped; enemies acting in another order; the map seed ignoring the floor; `probabilities`
  reversed.
- **Play-test.** The owner plays three runs, and one person who has not seen the project
  plays one from the archive.

The existing workspace checks run unchanged.

## Delivery

1. This record and the M32 row in `docs/DESIGN.md`.
2. `bindings/wasm` with the surface of D2 and the parity and refusal tests; layout and
   verification lines in `README.md` and `AGENTS.md`.
3. The game rules and their Node tests, after the short check of option C.
4. The page, the play-tests, the guide page and a minor release.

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

## Owner decisions (2026-12-25)

The owner took the proposed answer to each point.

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
