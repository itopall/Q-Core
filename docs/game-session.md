# A Session for games in the Godot binding (M33): design record

**Status:** approved by the owner (#512) with the proposed answer to each open point (recorded at
the end).

**Goal.** A Godot game can set the odds it wants, let a state fade, show how strongly two
things are linked, save and continue, and run on Windows. The kernel can do most of this
already; `QCoreSession` does not offer it.

**Why now.** The owner's aim is a desktop game on Steam, and four small 3D prototypes are being
built on the extension. Today it offers seven gates, `measure`, `reset` and three peeks.

**Out of scope.** The same surface in the C, WebAssembly and Python bindings; the MPS and
stabilizer engines in Godot; noise models per gate; macOS and consoles; Steam itself; a new
puzzle gate set; any change to gate matrices, the generator or existing results per seed.

## What was tried

A throwaway crate outside the repository, over the crates of v0.22.0 (`6c4b0f4`), on Linux
x86-64.

| Question | Result |
|---|---|
| Which odds can one qubit get from today's gates? | With up to 8 of `H X Z S T`: 0, 7.3, 14.6, 25, 42.7, 50 % and their complements. Longer sequences give more, but no game can plan with them |
| Which with `Ry(2·asin(√p))`? | Any: the largest error over p = 0, 0.001, …, 1 is 2.2e-16 |
| Do weights land on chosen qubits of a wider session? | Yes: `prepare_distribution([5, 3, 2])` on qubits 1 and 3 of 4 gives 0.5, 0.3, 0.2, 0 within 1e-15 |
| Does a peek change later results? | In rounding only. Peeking after each of 40 gates on 5 qubits changed amplitude bits in all 2000 seeds and a measured outcome in none |
| What does a copy of a session measure? | The outcome the original would get next, in 1000 of 1000 seeds: it copies the generator too |
| What does depolarizing one qubit of a linked pair do? | See the table below. It takes no random draw |

A pair prepared with 30 % for `11` and 70 % for `00`, then one qubit depolarized:

| Amount | Odds of that qubit | Odds of its partner | Correlation |
|---:|---:|---:|---:|
| 0 | 0.30 | 0.30 | 1.00 |
| 0.25 | 0.35 | 0.30 | 0.72 |
| 0.5 | 0.40 | 0.30 | 0.47 |
| 1 | 0.50 | 0.30 | 0.00 |

From the source:

- `Session` has no save or restore, and neither `SeededRng` nor `StateVector` can be made from a
  stored state.
- Gates wait in a queue until a call needs the state, so a session has a pending part as well.
- `Director::from_log` rebuilds a director from its log. The Godot class offers only `replay`,
  which checks a log and returns no director. A log of another Q-Core version is refused
  (`ReplayError::VersionMismatch`).
- `qcore_game::Gate` is both the puzzle's gate set and the parser of `apply_gate`.

## D1. Gates

- `apply_gate` also takes `Y`, `SDG`, `TDG` and `SWAP`. The binding gets a gate table of its own,
  so the puzzle's gate set and its levels stay as they are.
- `rotate(name, qubit, angle)` applies `RX`, `RY`, `RZ` or `P`, in radians and with Qiskit's
  conventions. An angle that is not finite is refused.

## D2. Odds

`prepare(qubits, weights)` gives a register of `k` qubits the odds `weights[i] / sum`, where bit
`j` of `i` is `qubits[j]`. "This room 50 %, that one 30 %, the third 20 %" is one call. It uses
`qcore_director::prepare_distribution`, which has the tests already.

The circuit is right only on qubits in |0⟩. `prepare` therefore refuses a qubit whose probability
of 1 exceeds 1e-12, and leaves the session as it was. A game calls `reset` first.

## D3. Save and restore

`save()` returns a `PackedByteArray`; `QCoreSession.restore(bytes)` returns a session or `null`.
The work is in the kernel: `Session::save` and `Session::restore` in `qcore-rt`, over constructors
from a stored state in `qcore-sim`.

**The state is stored, not the calls.** A list of calls would be small, but it grows with play,
takes longer to load the longer the game runs, and gives other bits when a later version changes a
kernel. A stored state loads at once and survives an update of the game.

- **Contents:** a tag, a format version, the engine, the number of qubits, the generator's four
  words, the amplitudes (or ρ) as little-endian doubles, and a checksum.
- **Size:** 16 · 2^n bytes for a pure state: 16 KiB at 10 qubits, 16 MiB at 20. For a mixed state
  (D4) 16 · 4^n: 1 MiB at 8 qubits, 16 MiB at 10.
- **Promise:** from a `save` on, the original and the restored session give the same bits for the
  same calls, on one build. `save` runs the queued gates like a peek does, so it can change later
  amplitudes by rounding, as measured above.
- **The generator is stored**, so loading a save and repeating the same action gives the same
  outcome. A player cannot reload until luck turns.
- **Refused on `restore`:** a wrong tag, an unknown format version, a wrong length (checked before
  anything is allocated), a wrong checksum, values that are not finite, a norm or trace that is not
  1 within 1e-6, a density matrix that is not Hermitian, and a generator of all zeros. The
  tolerance is wide so that the rounding of a long game never makes its own save unloadable. The
  checksum finds damage, not cheating.
- **Refused on `save`:** sessions with a noise model or a shared classical state, and the MPS and
  stabilizer engines. The Godot class makes none of them.

`QCoreDirector.from_log(text)` is added too, so a game continues a director from the log it already
has. The version rule stays: a director's log does not load in a game updated to another Q-Core
version. The guide says so; a game that updates should save between runs, not inside one.

## D4. States that fade

`QCoreSession.create_mixed(num_qubits, seed)` makes a session on the density matrix, and
`fade(qubit, amount)` depolarizes one qubit by `amount` in [0, 1]. A guard that was seen becomes
uncertain again, and a link weakens with time. `amount` 1 forgets the qubit.

- **Why a density matrix:** the odds shown are the average over everything that may have happened,
  and `measure` draws from exactly those odds. On a pure state a fade would be a hidden random
  event, and the odds shown afterwards would already know its result.
- **Limit:** 10 qubits in the binding (16 MiB). The kernel's own limit of 14 needs 4 GiB.
- `fade` on a session made with `create` is refused, and so is `amplitudes` on a mixed one, as the
  kernel does (`SimError::MixedState`).
- In the kernel this is `Session::depolarize`, run as an identity gate with a one-off error.

## D5. Links

`correlation(a, b)` returns the correlation of two qubits' measurement results, from −1 (always
opposite) through 0 to 1 (always equal), without collapsing. It is 0 when one of them is already
certain.

It covers what a player can observe by measuring. Two qubits can be entangled and still show 0:
`CZ` on two qubits in |+⟩ does. The documentation says this where the method is described.

## D6. Looking ahead

`fork(seed)` returns a copy with a generator of its own. A game can show "if you do this, the odds
become …" by acting on the copy.

The new seed is required. A plain copy would tell the original's next outcomes, as measured above.

## D7. Windows

Nobody has built the extension for Windows, and the owner has no Windows machine at hand. So a CI
runner is the check:

- a job on GitHub's Windows runner builds the extension with the MSVC toolchain, runs the binding's
  tests and both headless checks in the pinned Godot 4.8 for Windows;
- a parity check: one script with committed results gives the same outcomes and director logs on
  Linux and Windows, and amplitudes within 1e-12. The bits of `sin` and `cos` may differ between
  platforms (`docs/webassembly.md`), so equal bits are not promised;
- a save written on Linux, committed as a file, loads on Windows and continues with the same
  outcomes.

The release gets an archive `qcore-godot-<version>.zip`: an `addons/qcore` folder with the release
libraries for Linux and Windows, the `.gdextension` file and the licences, `gdext`'s MPL-2.0 notice
included. Since #534 it also holds the guide's Godot pages, because the repository is private. A game copies the folder and needs no Rust.

No person will have played on Windows after M33. That needs a player with a Windows machine.

## Tests (implementation)

- **Gates:** each new gate and rotation equals the kernel's bit for bit; `SDG` undoes `S` and `TDG`
  undoes `T` within 1e-12.
- **Odds:** `prepare` gives the weights within 1e-12, on qubits out of order too; a used qubit is
  refused without a change.
- **Save:** save, restore and continue equals the original bit for bit, at several points of random
  scripts, with queued gates, for both engines. Every refusal has a test, with each header field
  damaged once.
- **Fade:** the table above within 1e-12; odds shown equal the measured frequencies over many seeds
  within the standard error; no draw is used.
- **Links:** −1, 0 and 1 on known pairs, 0 for a certain qubit, and the `CZ` case.
- **Fork:** acting on a fork changes nothing in the original; two forks with one seed agree.
- **Unchanged:** the existing parity tests, the puzzle's levels and the dungeon's headless check
  pass as they are.
- **Mutation checks.** Each must fail a test: the generator left out of a save; the queue not run
  before a save; the bit order in `prepare` reversed; `fork` that keeps the original's generator;
  `fade` on the wrong qubit.

## Delivery

1. This record and the M33 row in `docs/DESIGN.md`.
2. Gates, `prepare`, `correlation` and `fork`.
3. `save`, `restore` and `QCoreDirector.from_log`.
4. `create_mixed` and `fade`, with their saves.
5. The Windows job and the release archive.
6. The guide page, the changes the prototypes asked for, and a minor release.

Step 2 comes first because the prototypes can use it at once.

## Delivery record

**Step 2, gates, odds, links and forks (#514).** As in D1, D2, D5 and D6. `correlation` returns
`NAN` on an error, since every number from −1 to 1 is a valid answer.

**Step 3, save and restore (#516).** As in D3.

- The format is described in `crates/qcore-rt/src/session/save.rs`; a save has 52 bytes besides the
  state. A test compares one with the bytes a separate Python script wrote from that description.
- `restore` tolerates a norm or trace up to 1e-6 from 1, where this record first said 1e-9. After
  40 000 gates on 5 qubits the drift is below 1e-9 in both engines.
- `restore` in Godot already reads a density-matrix save; making such a session comes with step 4.

**Step 4, states that fade (#518).** As in D4. `Session::depolarize` refuses a session on another engine
with `SimError::NeedsDensityMatrix`. It leaves out the session's own noise model: the identity gate
it runs is not a gate of the game.

**Step 5, Windows and the release archive (#520).** As in D7.

- The parity script is `bindings/godot/tests/platform_parity.rs`. The two Linux saves, one of each
  engine, lie beside the puzzle's headless check, which loads them in Godot too.
- The Windows library links the C runtime statically, since a player's machine may lack the
  Visual C++ runtime. The Linux library is linked in the `manylinux_2_28` image, as the wheels
  are: one built on Ubuntu 22.04 needs glibc 2.35 and would not load on older systems.
- `tools/package_godot_addon.py` refuses a library that breaks either rule.
  `tools/check_godot_addon.py` runs the puzzle's headless check on the finished archive; the
  release workflow does so on both platforms before it attaches the file.
- The addon asks for Godot 4.6, the version of the API the extension is compiled against. The
  example projects still say 4.1.

**Step 6, the guide page and what the prototypes needed (#522).** Released as v0.23.0 (#524). The
rules of the four prototypes, built on the seven gates of v0.22.0, were read for what they had
to work around:

| Worked around by hand | Prototypes | Now |
|---|---|---|
| Odds and turns from chains of `H`, `T` and `S`, seven fixed odds in one table | all but one | `prepare`, `rotate` (step 2) |
| A second session that repeats every move to preview the next one | one | `fork` (step 2) |
| A sum over all basis states to find what is linked | one | `correlation` (step 2) |
| A sum over all basis states for the odds of one enemy on two qubits | one | **new:** `odds` |

- `odds(qubits)` is the reading side of `prepare`, with the same order. It is the only addition.
- The prototypes still run on the v0.22.0 library; they were read, not moved to the new calls.
- `docs/guide/godot-games.md` shows one rule file, `examples/godot-puzzle/guide/two_guards.gd`.
  The puzzle's headless check runs it and compares the lines the guide shows.

## After M33: Android (#552)

**Why.** The owner wants the game prototypes on a phone. gdext builds for Android as it is, and none of
Q-Core's code depends on the platform: nothing in `crates/` or `bindings/godot/src` changed.

**What.** `tools/build_godot_android.py` builds the extension with the NDK for arm64 (phones) and x86-64
(emulators), API 24 and newer, the oldest Godot 4.8 exports to. The release workflow does so with the
runner's NDK, and `qcore.gdextension` names both libraries, so an export takes the right one along. No
32-bit library: such phones are rare, and nothing here has been checked on 32 bits.

**Checked.** The arm64 build of the binding's tests runs on Android's C library in a processor emulator
(`--test`), the x86-64 one ran in an Android 11 emulator. The parity script gave the committed outcomes,
logs and saves on both. `tools/package_godot_addon.py` refuses a library for another processor, one linked
against glibc, or one not aligned for the 16 KiB memory pages of newer phones. No check runs Godot on
Android in CI: that needs an emulator with a graphics card of its own.

## After M33: a panel that shows the session (#546)

**Why.** While a game runs, nothing showed what its session holds: designers printed numbers
or read amplitudes by hand. With `wave`, `correlation` and `entanglement` (#528, #542) there is
enough to draw it.

**What.** `QCoreSessionPanel`, a GDScript `PanelContainer` in the addon
(`bindings/godot/addon/session_panel.gd`), shows per qubit the odds of 1, the wave as a dial and
`entanglement_with_rest`, and for every pair `entanglement` and `correlation` as a grid with
tooltips. It reads every `refresh_seconds`, toggles on a key (F3), keeps to a screen corner
(`corner`, `margin`), has a `compact` size, and leaves out the pairs above `max_pair_qubits`. It only reads, so outcomes per seed stay the same. It is a script and
not a Rust class because a game designer changes its look, and the addon ships it as text.
`QCoreSession.is_mixed()` (over `Session::is_mixed` in `qcore-rt`) lets it skip
`entanglement_with_rest` on a mixed session instead of logging an error at every refresh.
The puzzle's headless check compares what the panel shows with the session's own reads, and
`tools/check_godot_addon.py` runs that check on the packed addon.

## After M33: how entangled two things are (#542)

**Why.** `correlation` says how often two outcomes agree in the basis they are measured in. It
cannot tell a link that only shows in that basis from a real one: two qubits in an even mix of
|00⟩ and |11⟩ agree every time and share nothing, and in a three-qubit GHZ state every pair
agrees every time while no pair holds the link. İki Dünya computes `2·|ad − bc|` from the
amplitudes by hand for its two-part puzzles, and has nothing for three parts.

**What.** `qcore_director::register::entanglement(session, a, b)` is the concurrence of the
two-qubit state of `a` and `b` with every other qubit traced out (Wootters 1998): 0 for no
entanglement, 1 for a Bell pair in any basis. It works on pure and mixed sessions, so it shows
how much link survives noise: forgetting a share `x` of one qubit of a Bell pair leaves
`max(0, (3(1 − x) − 1) / 2)`, the Werner value. For two qubits of a pure state it equals İki
Dünya's `2·|ad − bc|`. `entanglement_with_rest(session, qubit)` is `2·√det ρ` of the qubit's own
state, how tied it is to all the others together; GHZ gives 1 for each qubit and 0 for each
pair. It needs a pure session (`RegisterError::NeedsPureState`), since on a mixed one noise and
entanglement look the same.

**How.** The 4×4 reduced state is summed from the amplitudes or the density matrix; `√ρ ρ̃ √ρ`
comes from two complex Jacobi eigen-decompositions of 4×4 matrices, so the cost beyond
one pass over the state does not grow with the number of qubits. The square roots
of eigenvalues near zero cost about half the digits, so values are good to about 1e-8. Nothing is
drawn, so a call leaves later bits as they were. Godot has `entanglement` and
`entanglement_with_rest`, C `qcore_session_entanglement` and `_with_rest` (ABI version unchanged;
a mixed session gives `QCORE_ENGINE_ERROR` for the second), JavaScript `entanglement` and
`entanglementWithRest`, and Python `Session.entanglement` and `entanglement_with_rest`. The C
and JavaScript parity scripts read both on both engines.

## After M33: turns under a condition (#540)

Game designers ask for effects that apply partly and only under a condition: Google's notes on
designing quantum games name a conditional `quantum_if` and partial `effect_fraction`, and another
game library makes every gate partial or conditional. The bindings had `rotate` and the fixed gates
`CX`, `CZ` and `SWAP`.

`qcore_director::register::rotate_if(session, rotation, controls, target, angle)` turns `target`
only where every control is 1. It is exact for any number of controls: a controlled `RZ(θ)` is a
multi-controlled phase `θ` on the controls and the target and `−θ/2` on the controls alone, which
leaves no relative phase between the cases; `RX` and `RY` are that turn after a basis change of
the target (`H`, and `S†` then `H`). `P` is the multi-controlled phase. Nothing is read, so a
refused call leaves the session and its later bits as they were. Godot has `rotate_if`, C
`qcore_session_rotate_if` (ABI version unchanged), JavaScript `rotateIf` and Python
`Session.rotate_if`; the parity scripts of C and JavaScript run it on both engines.

## After M33: waves and links of a chosen strength (#528)

**Why.** The prototypes were read again after v0.23.0. Two of them compare amplitudes by hand to
learn whether two ways will add up or cancel (`kuantum-soygun`: `against`, `odds_after_meeting`;
`iki-dunya`: `coherence`, `hands`). No call of M33 gives this: `odds` and `correlation` show what
measuring finds, and the phase shows in neither. A third, `kuantum-zindan`, ties its loose link to
one fixed strength.

**`wave(qubits)`** returns `(⟨X…X⟩, ⟨YX…X⟩)` as a `Vector2`.

- For `√(1−p)|0…0⟩ + e^{iφ}√p|1…1⟩` it is `2√(p(1−p)) · (cos φ, sin φ)`, and the same with any of the
  qubits after the first flipped, so links that always differ need no other call. The two
  observables anticommute, so the length never exceeds 1.
- `(1 + x) / 2` is the probability of 0 after the ways meet. This is the number `kuantum-soygun`
  rebuilds from square roots of odds and a sign.
- It reads the kernel's exact expectation values: no draw, no collapse, mixed sessions included.
- A `Vector2` is single precision in Godot. It is for drawing and for comparing with a tolerance;
  `length()` and `angle()` are what a game asks for. `NAN` on an error, since `(0, 0)` is a valid
  answer.
- Not taken: `expectation(letters, qubits)`, the general form. It covers more, but a game would
  have to know which letters to ask for.

**Other bindings.** The C and WebAssembly bindings offer the surface of M33 and these two calls since
#530 (`docs/c-abi.md`, `docs/webassembly.md`), and the Python `Session` since #536 (gates and rotations
through `apply`; no director).

**`link(a, b, agreement)`** turns a fresh `b` by `RY` and then applies `CX(a, b)`.

- The share of equal outcomes is `agreement` for any odds of `a`, within 1e-12. `correlation` gives
  another number: `2 · agreement − 1` at even odds of `a`, and closer to 0 at uneven ones.
- **The order matters.** The guide's recipe so far was `CX`, then `RY` on `b`. Its outcomes have the
  same odds, but `b` keeps a full record of `a` whatever the angle: the wave of `a` is gone even at
  0.5, where the two agree only by chance. With `RY` first, `2√(s(1−s))` of the wave is left, all of
  it at 0.5 and nothing at 0 and 1.
- `b` must be in |0⟩, checked as in `prepare`. A link that exists is not changed: `fade` weakens it.

**Mutation checks.** Each fails a test: `RY` after `CX`, `Y` on the last qubit instead of the first,
and `agreement` taken as the share of different outcomes.

## Owner decisions (2026-12-26)

The owner took the proposed answer to every point.

1. **Save** (D3). (a) the state itself; (b) the list of calls, replayed on load. *Decided: (a).*
2. **Reloading** (D3). (a) the same action after a load gives the same outcome; (b) a fresh draw
   after each load. *Decided: (a).*
3. **Fading** (D4). (a) a density matrix, at most 10 qubits; (b) random events on a pure state, more
   qubits, but odds that give the event away. *Decided: (a).*
4. **CI** (D7). A Windows job in `ci.yml`, on the same triggers as the others. *Decided: yes.*
5. **Release archive** (D7). (a) ready libraries for Linux and Windows attached to each release; (b)
   games build the extension themselves. *Decided: (a).*
