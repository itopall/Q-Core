# C ABI binding for games (M31): design record

**Status:** implemented — proposal #463 (PR #464), design #465 (PR #466, approved by the
owner with the proposed answer to each open point at the end of this file), slices #470
(PR #472) and #474 (PR #475), and example, guide and close-out #476.

**Goal.** A game engine or language without a Rust binding can use Q-Core. M31 adds
`bindings/c`: a shared library and a committed header, `qcore.h`, over the `Session` and
`Director` operations the Godot extension already offers (`docs/godot-puzzle.md`,
`docs/director.md`). Results through C equal the Rust API bit for bit (M31 row in
`docs/DESIGN.md`).

**Out of scope** (#463): Unity itself (its C# layer, package and sample) and every
platform not tested here; the circuit puzzle; OpenQASM input and rotation gates; `run`
and `Counts`; noise models and the other engines; shared classical state; gradients and
optimizers; `Director::from_log`; callbacks and asynchronous calls; prebuilt binaries; an
ABI promise across Q-Core versions; WebAssembly; a CI job for the binding; any change to
the IR, the backends or the Godot binding.

**What was tried.** A throwaway crate outside the repository, with four C functions over
`Session`, checked the claims marked *(probed)*: Linux x86-64, Rust 1.100.1, the system
`gcc`. Nothing here has been tried on another platform, and `cbindgen` has not been run.

## D1. The crate

`bindings/c`, package `qcore-c`, library `qcore_c` (`libqcore_c.so`), edition 2021,
`crate-type = ["cdylib", "rlib"]`; the `rlib` is for the Rust tests. It has its own
`[workspace]` table and a committed `Cargo.lock`, like the other bindings. Its only
dependencies are path dependencies on `qcore-ir`, `qcore-sim`, `qcore-rt` and
`qcore-director`.

It calls those crates directly and shares nothing with `bindings/godot`, whose `core`
module sits beside `gdext` and turns every error into a string (owner decision 9). It does
not need `qcore-game` either: the scope named that crate for its gate names, and D3 uses
numeric codes instead.

| Module | Holds | `unsafe` |
|---|---|---|
| `raw` | null and alignment checks; pointers to references, slices and strings; writes to the caller's memory | yes |
| `session`, `director` | the exported functions, each a thin call into safe code | yes: the function itself and its calls to `raw` |
| `status` | status codes, error mapping, the last error | no |
| `guard` | the panic guard and the poisoned flag | no |

Outside the crate, the first implementation step adds `bindings/c` to the root manifest's
`exclude` list and its `target` to `.gitignore`.

## D2. The boundary

These rules hold for every function; the header states them once, at the top.

- **Status.** Every function returns `int32_t`, a status code, except the two `free`
  functions (`void`) and `qcore_abi_version`. Results go through output pointers.
- **Handles.** `QcoreSession` and `QcoreDirector` are opaque. `new` writes a handle, or
  null when it fails. `free` accepts null. Using a handle after `free`, freeing it twice
  or passing a pointer the library did not make is undefined, as with `free` in C
  (owner decision 5).
- **Memory.** Inputs are read during the call and never kept. Outputs go to memory the
  caller owns. Handles are the only library memory the caller ever holds.
- **Fixed-width types only:** `int32_t`, `uint32_t`, `uint64_t`, `size_t`, `double`,
  `uint8_t` for a bit (0 or 1). No structs by value, no callbacks, no C `enum` in a
  signature (its size is the compiler's choice). This is also what C# P/Invoke handles
  without custom marshalling.
- **Strings.** Keys and names are NUL-terminated UTF-8. A replay log is a pointer and a
  length, because `Director` accepts a key that holds a NUL *(probed)* and such a log
  would otherwise be cut short.
- **Output sizes.** `probabilities`, `amplitudes` and the text functions take a capacity
  and always write the needed size to `needed`; for text, `needed` excludes the
  terminating NUL, so the buffer must hold `needed + 1`. A null buffer with capacity 0 is
  the way to ask for the size, and returns `QCORE_BUFFER_TOO_SMALL`. The other array
  outputs have a size the arguments fix (one intent per member, one bit per factor, four
  intent probabilities), and the caller passes it; there a null buffer is
  `QCORE_NULL_POINTER` even with capacity 0, since there is no size to ask for.
- **Order of checks.** Null, alignment and counts, poisoned handle, UTF-8, output
  capacity, and only then the library call. **A refused call leaves the handle as it
  was.**
- **Threads.** A handle may move between threads but is used by one at a time;
  `Session` and `Director` are `Send` *(probed)*, and the crate asserts it at compile
  time. Different handles are independent.
- **Unloading.** The library stays loaded until the process ends: from 16 qubits the
  kernels start rayon's global thread pool, which has no shutdown.

**Peeks are calls that count.** `Session` queues unitary gates and runs them when a
measurement or a peek needs the state, so a peek decides where gate fusion splits. The
same gates with and without peeks agree within rounding but not in every bit *(probed)*.
Two consequences:

- "The same calls" in the parity criterion includes `probability`, `probabilities` and
  `amplitudes`;
- a size query or a buffer that is too small is answered from the qubit count, before
  the session is touched. Otherwise a C caller that asks for the size first would get
  different bits from a Rust caller that does not.

## D3. The functions

27 functions: 3 general, 9 for the session, 15 for the director.

```c
#define QCORE_ABI_VERSION 1
#define QCORE_MAX_QUBITS 20

/* Gate codes. Two-qubit gates take (control, target). */
#define QCORE_GATE_H 0
#define QCORE_GATE_X 1
#define QCORE_GATE_Z 2
#define QCORE_GATE_S 3
#define QCORE_GATE_T 4
#define QCORE_GATE_CX 5
#define QCORE_GATE_CZ 6

/* Intents: also the order of weights and of the intent distribution. */
#define QCORE_INTENT_PATROL 0
#define QCORE_INTENT_CHASE 1
#define QCORE_INTENT_FLEE 2
#define QCORE_INTENT_AMBUSH 3

#define QCORE_EVENT_NOISE_HEARD 0
#define QCORE_EVENT_PLAYER_NEAR 1
#define QCORE_EVENT_DAMAGED 2
#define QCORE_EVENT_ALLY_DOWN 3
#define QCORE_EVENT_PLAYER_GONE 4

typedef struct QcoreSession QcoreSession;
typedef struct QcoreDirector QcoreDirector;

uint32_t qcore_abi_version(void);
int32_t qcore_version(char *buf, size_t cap, size_t *needed);
int32_t qcore_last_error(char *buf, size_t cap, size_t *needed);

int32_t qcore_session_new(uint32_t num_qubits, uint64_t seed, QcoreSession **out);
void    qcore_session_free(QcoreSession *session);
int32_t qcore_session_num_qubits(QcoreSession *session, uint32_t *out);
int32_t qcore_session_apply_gate(QcoreSession *session, int32_t gate,
                                 const uint32_t *qubits, size_t num_qubits);
int32_t qcore_session_measure(QcoreSession *session, uint32_t qubit, uint8_t *out);
int32_t qcore_session_reset(QcoreSession *session, uint32_t qubit);
int32_t qcore_session_probability(QcoreSession *session, uint32_t qubit, double *out);
int32_t qcore_session_probabilities(QcoreSession *session, double *out, size_t cap,
                                    size_t *needed);
/* Interleaved (re, im): needed is 2 * 2^n doubles. */
int32_t qcore_session_amplitudes(QcoreSession *session, double *out, size_t cap,
                                 size_t *needed);

int32_t qcore_director_new(uint64_t run_seed, QcoreDirector **out);
void    qcore_director_free(QcoreDirector *director);
int32_t qcore_director_run_seed(QcoreDirector *director, uint64_t *out);
int32_t qcore_director_stream_seed(QcoreDirector *director, const char *key,
                                   uint64_t *out);
int32_t qcore_director_set_disposition(QcoreDirector *director, const char *key,
                                       const double *weights, size_t num_weights);
int32_t qcore_director_set_decoherence(QcoreDirector *director, const char *key,
                                       double strength);
int32_t qcore_director_decoherence(QcoreDirector *director, const char *key, double *out);
int32_t qcore_director_push_event(QcoreDirector *director, const char *key,
                                  int32_t kind, double magnitude);
int32_t qcore_director_intent_distribution(QcoreDirector *director, const char *key,
                                           double *out, size_t cap);
int32_t qcore_director_decide(QcoreDirector *director, const char *key, int32_t *out);
int32_t qcore_director_decide_pack(QcoreDirector *director, const char *pack_key,
                                   const char *const *member_keys, size_t num_members,
                                   double strength, int32_t *out, size_t cap);
int32_t qcore_director_generate_world(QcoreDirector *director, const char *key,
                                      const char *const *names, const double *priors,
                                      size_t num_factors,
                                      const uint32_t *link_from, const uint32_t *link_to,
                                      const double *link_strength, size_t num_links,
                                      uint8_t *out, size_t cap);
int32_t qcore_director_roll_loot(QcoreDirector *director, const char *key,
                                 const double *weights, size_t num_weights, double luck,
                                 uint32_t *out);
int32_t qcore_director_log(QcoreDirector *director, char *buf, size_t cap,
                           size_t *needed);
int32_t qcore_director_replay(const char *text, size_t len, uint64_t *lines,
                              uint64_t *decisions, uint64_t *error_line);
```

- **Codes, not names** (owner decision 10). Intent codes are `Intent::index`. Event codes
  are this crate's own; a test turns every `EventKind` into its code and back with an
  exhaustive `match`, so a new Rust variant does not compile until it has a code. Gate
  codes call the matching `qcore-ir` builder (`h`, `x`, …, `cz`).
- **Links** are three parallel arrays, all allowed to be null when `num_links` is 0.
- **Loot takes no item names.** They change neither the roll nor the log, which leaves
  them out; the caller has them by index.
- **Counts** are checked against the Rust limits (2 qubits, 4 members, 16 factors, 16
  weights) before a slice is made. The number of links has no limit in Rust, so it is
  checked only against the largest slice Rust allows.
- **Keys.** `stream_seed` and `decoherence` accept any UTF-8 text, because their Rust
  counterparts check no key; the other functions refuse an invalid key.
- **`QCORE_MAX_QUBITS`** (owner decision 7). `Session::new` takes up to 30 qubits, a 16 GiB
  state. When the allocation fails the process aborts, and no guard can stop it
  *(probed, under a 4 GB address-space limit)*. At 20 qubits the state is 16 MiB and
  `probabilities` needs 8 MiB more. Zero qubits are accepted, as in Rust.
- **`qcore_abi_version`** returns the constant the library was built with. A caller
  compares it with its header's and stops when they differ. The number goes up when a
  function, a code or a rule changes; adding one leaves it as it is.

## D4. Errors

| Code | Name | When |
|---|---|---|
| 0 | `QCORE_OK` | |
| 1 | `QCORE_NULL_POINTER` | a required pointer is null |
| 2 | `QCORE_INVALID_UTF8` | a key, a name or a log is not UTF-8 |
| 3 | `QCORE_INVALID_ARGUMENT` | misaligned pointer, unknown code, wrong count, value out of range, invalid key |
| 4 | `QCORE_BUFFER_TOO_SMALL` | the output does not fit |
| 5 | `QCORE_TOO_MANY_QUBITS` | above `QCORE_MAX_QUBITS` |
| 6 | `QCORE_ENGINE_ERROR` | any other `SimError` or `IrError`, or a decision counter at its maximum |
| 7 | `QCORE_REPLAY_FORMAT` | `MissingHeader`, `UnsupportedFormat`, `Malformed` |
| 8 | `QCORE_REPLAY_VERSION` | `VersionMismatch`: the log is from another Q-Core version |
| 9 | `QCORE_REPLAY_MISMATCH` | `Mismatch`, `CounterMismatch`, or a line the director rejects |
| 10 | `QCORE_PANIC` | the call panicked; the handle is now poisoned |
| 11 | `QCORE_POISONED` | an earlier call on this handle panicked |

- The three replay codes separate what a game treats differently: a broken file, another
  version, and a result that does not reproduce. `error_line` is the 1-based line, or 0
  when the error has none or the log is not UTF-8. A refused log leaves `lines` and
  `decisions` unwritten; a replay that succeeds writes 0 to `error_line`.
- `DirectorError::Ir` and `DirectorError::Sim` are always `QCORE_ENGINE_ERROR`: the caller
  of a director function passes no circuit.
- `DirectorError` is mapped with an exhaustive `match`. `SimError` has many variants this
  surface cannot reach, so the ones without a code of their own become
  `QCORE_ENGINE_ERROR`.
- `qcore_last_error` returns the message of the last failed call on the calling thread,
  from the Rust error's `Display`. Success does not clear it, and `qcore_last_error`
  itself never changes it. Read it on the same thread, before the next call.

## D5. Panics

Library code returns errors, so a panic is a bug; the guard keeps it from ending the
game. Each exported function runs its body in `catch_unwind`. On a panic the handle is
marked poisoned, because its state may be half changed, and every later call except
`free` returns `QCORE_POISONED`. A call without a handle (`new`, `replay`,
`qcore_version`) only returns `QCORE_PANIC`. Without the guard, Rust ends the process
when a panic reaches an `extern "C"` function.

- The guard works only with unwinding, so the crate refuses to compile with
  `panic = "abort"` (`compile_error!`).
- Rust's panic hook still prints to standard error. The library leaves the hook alone:
  it belongs to the process.
- A failed allocation and a stack overflow end the process. D3's limits keep the sizes
  small; nothing else can be done from here.

## D6. `unsafe`

`docs/DESIGN.md` limits `unsafe` to the AVX2 calls in `qcore-sim`, and `bindings/godot`
has the one `unsafe impl` that `gdext` asks for. A C ABI cannot be written without it.
The first implementation step records `bindings/c` in `docs/DESIGN.md` as a separate
exception (owner decision 8), with these limits:

- `crates/` gains none.
- In `bindings/c`, only `raw`, `session` and `director` may use it; `status` and `guard`
  carry `#![forbid(unsafe_code)]`.
- The crate denies `unsafe_op_in_unsafe_fn`, `clippy::undocumented_unsafe_blocks` and
  `clippy::missing_safety_doc`, so every block states why it is sound and every exported
  function has a `# Safety` section, which the header repeats.
- `raw` never makes a Rust reference to output memory, which may be uninitialised or
  overlap an input: results are computed first and then copied out through raw pointers.

## D7. The header

`bindings/c/include/qcore.h` is committed and generated by the `cbindgen` command-line
tool (owner decision 6), pinned to 0.29.4, the current release. It is a tool like `maturin`:
no manifest names it. It is MPL-2.0, which does not reach the header it writes.

- `cbindgen.toml`: C with `cpp_compat` (so C++ can include it) and `usize_is_size_t`;
  `pub const` items become the `#define`s of D3.
- The exported functions are written out, not produced by a macro: `cbindgen` reads the
  source without expanding macros.
- The check is `cbindgen` with `--verify`, which fails when the committed file differs. It
  also rewrites that file, so only the first run after a change reports it. It joins the binding's verification commands in `AGENTS.md`.

C does not compare signatures at link time, so a header written by hand can be wrong
with no error anywhere: the C test program catches a wrong signature only where the wrong
type changes a result.

## D8. Determinism

The binding adds no randomness, no threads and no arithmetic: seeds pass through as
`uint64_t`, and doubles are copied. For the same Q-Core version, seed and calls (peeks
included, D2), results equal the Rust API bit for bit and do not depend on the thread
count. No existing crate changes, so counts per seed are unchanged.

## Tests (implementation)

- **The C program.** `bindings/c/tests/parity.c` runs a fixed script over both handles
  and prints every result, doubles as their bit patterns in hex. A Rust integration test
  compiles it against the committed header (`-std=c11 -Wall -Wextra -Werror -pedantic`),
  runs it, and compares the output with the same script on `Session` and `Director`. It
  also compiles a C++ file that includes the header. No C compiler is a failure, not a
  skip.
- **Finding the library.** `cargo test` alone does not put the shared library in
  `target/debug` with this toolchain *(probed)*, so the test first runs `cargo build` on
  the crate, which does *(probed)*.
- **Session script.** All seven gates, measurement, reset and peeks on 1, 3 and 17
  qubits; 17 is above the 16 from which kernels run in parallel.
- **Director script.** Dispositions, decoherence, every event kind, `decide`, packs of 1
  to 4, a world with links and one without, loot tables of 2 to 16, and the log text.
- **Replay.** The Rust test replays the log C wrote; C replays a log Rust wrote. A
  tampered line, another version and a truncated header give their code, and the line
  matches Rust's.
- **Refusals.** For every function: each pointer null, and where they apply invalid
  UTF-8, an unknown code, a wrong count and a buffer one element short. Two handles run
  the same script, one with a refused call before every step, and must give the same
  bits. The script has gates still queued when a size query is made, the case D2
  describes.
- **Panics.** A unit test runs the guard with a closure that panics on a real handle: the
  status is `QCORE_PANIC`, the next exported call on it returns `QCORE_POISONED`, another
  handle still works, and `free` succeeds. No exported function exists for this.
- **AddressSanitizer.** The C program built with `-fsanitize=address` exits cleanly, and a
  copy that skips one `free` fails *(both probed)*, once for each kind of handle. The
  program clears its stack before it exits: a stale copy of a handle there hides a leak. The Rust library is not instrumented,
  so this finds leaks and errors in the caller's memory, not a bad read inside Rust.
- **Examples.** The two C examples must print the output the documentation shows
  (`.expected.txt` beside each) and run clean under AddressSanitizer. That run puts the
  example on its own thread: LeakSanitizer does not search the stack of a finished thread,
  where a stale handle would hide a missing `free`.
- **Mutation checks.** Each must fail a test: real and imaginary parts swapped; the
  capacity check moved after the library call, in `probabilities` and in `decide_pack`;
  `needed` for text counting the NUL; two event codes swapped; the poisoned flag not
  set; `link_from` and `link_to` swapped; the replay `error_line` off by one; `free` that
  does not free. A changed parameter type must fail the header check.

The existing workspace checks run unchanged. M31 shipped without a CI job for the
binding; the `c` job came later (#490).

## Delivery

1. The design (this record).
2. The crate with D2 and D4 to D7, the general and `Session` functions, the header, the C
   test harness, the `unsafe` decision in `docs/DESIGN.md`, and the layout and
   verification lines in `README.md` and `AGENTS.md`.
3. The `Director` functions and replay.
4. A small C example (`examples/c-director/`), the binding's README and a guide page, then
   the close-out and a minor release. `tools/sync_guide.py` and its test check only
   Python and Rust blocks, so this step teaches them C blocks as well.

## After M33: the session a game needs (#530)

M33 (`docs/game-session.md`) gave the Godot class what a game does with a session. The C functions
follow, 12 more:

- **Creating:** `qcore_session_new_mixed`, `qcore_session_fork`, `qcore_session_restore`.
- **Acting:** `qcore_session_rotate`, `qcore_session_prepare`, `qcore_session_link`,
  `qcore_session_fade`, and the gate codes 7 to 10.
- **Reading:** `qcore_session_odds`, `qcore_session_correlation`, `qcore_session_wave`,
  `qcore_session_save`.
- **Director:** `qcore_director_from_log`.

What each does is in `docs/game-session.md`. The logic of `prepare`, `odds`, `correlation`, `link` and
`wave` moved from `bindings/godot` to `qcore_director::register`, so the three bindings call one copy
(owner decision 9 kept the C binding from sharing `bindings/godot`, not the kernel).

- **`QCORE_ABI_VERSION` stays 1:** functions and codes were added, none changed.
- **`QCORE_SAVE_FORMAT`** (12) is a code of its own: a game treats a damaged save differently from a
  wrong argument.
- **Limits.** A mixed session has at most 10 qubits, 16 MiB as a pure one of 20. A save larger than
  either is refused before it is read, so `restore` cannot ask for more memory than `new`.
- **A refusal that reads.** `prepare` and `link` look at the state to see that a qubit is unused, and
  that runs the queued gates. A call refused for this reason changes no odds, but it counts as a call
  in the sense of D2. Every other refusal leaves the bits as they were; the parity script checks it.
- **Tests.** One script on pure and mixed sessions gives the bits of the Rust API, saves included, with
  and without refused calls in between.

## After M33: turns under a condition (#540)

`qcore_session_rotate_if(session, rotation, controls, num_controls, qubit, angle)` turns `qubit`
with a `QCORE_ROTATION_` code only where every control is 1 (`docs/game-session.md`, "After M33:
turns under a condition"). A function was added, so `QCORE_ABI_VERSION` stays 1. Refusals are
`QCORE_INVALID_ARGUMENT` (no controls, a qubit twice or out of range, an unknown code, an angle
that is not finite) or `QCORE_NULL_POINTER`, and change nothing.

## After M33: how entangled two things are (#542)

`qcore_session_entanglement(session, a, b, out)` and `qcore_session_entanglement_with_rest(session,
qubit, out)` write values from 0 to 1 (`docs/game-session.md`, "After M33: how entangled two
things are"). Functions were added, so `QCORE_ABI_VERSION` stays 1. A qubit out of range or the
same qubit twice is `QCORE_INVALID_ARGUMENT`, a NULL pointer `QCORE_NULL_POINTER`, and
`_with_rest` on a mixed session `QCORE_ENGINE_ERROR`; nothing is written then.

## Owner decisions (2026-12-23)

The owner took the proposed answer to each point. Points 1 to 9 are those of #463, now
with concrete values; point 10 came with this record.

1. **Number.** *Decided:* keep M31. M30 stays named for CMA-ES, and the two tracks do
   not depend on each other.
2. **Unity.** (a) a later milestone; (b) here. *Decided: (a).* Neither Unity nor a .NET
   SDK was found on the development machine. The types of D2 are chosen so that a C#
   layer needs no change here.
3. **First surface.** (a) `Session` and the director; (b) the director only; (c) also the
   puzzle. *Decided: (a),* the 27 functions of D3.
4. **Gates.** (a) the seven gates of the Godot binding; (b) also OpenQASM text, which
   brings rotations and whole circuits. *Decided: (a),* with (b) as the first addition:
   it would be one new function and break nothing.
5. **Handles.** (a) opaque pointers; (b) integer ids in a table inside the library, which
   turn use after free into an error at the cost of a global lock. *Decided: (a).*
6. **Header.** (a) `cbindgen` 0.29.4 as a pinned tool, run by hand; (b) written by hand.
   *Decided: (a).* Installing it is a separate yes, needed before step 2.
7. **Qubit limit.** (a) 20 qubits, 16 MiB; (b) 24 qubits, 256 MiB; (c) Rust's 30.
   *Decided: (a).* Raising it later breaks no caller.
8. **`unsafe`.** *Decided:* allow it in `bindings/c` under the limits of D6, recorded in
   `docs/DESIGN.md` as its own exception.
9. **Godot's `core` module.** (a) `bindings/c` calls the library crates directly and
   repeats a few thin conversions; (b) `core` moves to a shared crate. *Decided: (a).*
   Strings would lose the error kinds, and (b) changes a working binding.
10. **Codes or names** for gates, intents and events. (a) integer constants; (b) the
    strings the Godot binding uses. *Decided: (a).* A misspelt constant fails to
    compile, a misspelt string only at run time, and an intent comes back without a
    buffer.
