# Games through C

[`bindings/c`](../../bindings/c) builds a shared library, `qcore_c`, with a C header,
[`qcore.h`](../../bindings/c/include/qcore.h). Use it from an engine or a language that
can call C and has no Q-Core binding of its own. It covers the interactive
[session](sessions.md) and the [quantum director](director.md) with its replay log. The
same seed and the same calls give the same bits as in Rust.

## Build

With a Rust toolchain, from the repository root:

```bash
cargo build --release --manifest-path bindings/c/Cargo.toml
```

It is written to `bindings/c/target/release/` (`libqcore_c.so` on Linux). Only Linux
x86-64 has been tested, and there are no prebuilt binaries.

## A floor run by the director

[`examples/c-director`](../../examples/c-director) plays one dungeon floor: the director
draws the floor's conditions, decides for a goblin and a pack of wolves, and rolls the
chest. The program then replays the log, and shows that a changed log is refused.

<!-- example: examples/c-director/director.c -->
```c
/*
 * One dungeon floor run by the quantum director, over the public header only: what the
 * floor is like, what its enemies do, what the chest holds, and a replay of the log that
 * finds a changed result. README.md has the build command.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "qcore.h"

#define COUNT(array) (sizeof(array) / sizeof *(array))

/* In the order of the QCORE_INTENT_ codes. */
static const char *const INTENTS[] = {"patrol", "chase", "flee", "ambush"};

/* True when a call succeeded; if not, prints the library's message for it. */
static bool ok(const char *call, int32_t status) {
    char message[256] = "";
    size_t needed = 0;
    if (status == QCORE_OK) {
        return true;
    }
    qcore_last_error(message, sizeof message, &needed);
    fprintf(stderr, "%s gave status %" PRId32 ": %s\n", call, status, message);
    return false;
}

/* Draws the floor's conditions. A storm makes fog likelier, and fog makes riches likelier. */
static bool make_floor(QcoreDirector *director, bool *storm, bool *riches) {
    static const char *const names[] = {"storm", "fog", "riches"};
    const double priors[] = {0.5, 0.3, 0.2};
    const uint32_t from[] = {0, 1}, to[] = {1, 2};
    const double strength[] = {0.4, 0.3};
    uint8_t is_on[COUNT(names)];
    uint64_t map_seed = 0;

    if (!ok("generate_world",
            qcore_director_generate_world(director, "floor:1", names, priors, COUNT(names),
                                          from, to, strength, COUNT(from), is_on,
                                          COUNT(is_on)))
        /* For the game's own generator, so that the map follows from the run seed too. */
        || !ok("stream_seed", qcore_director_stream_seed(director, "map:1", &map_seed))) {
        return false;
    }
    printf("floor 1:");
    for (size_t i = 0; i < COUNT(names); i++) {
        printf(" %s=%s", names[i], is_on[i] ? "yes" : "no");
    }
    printf(", map seed %016" PRIx64 "\n", map_seed);
    *storm = is_on[0];
    *riches = is_on[2];
    return true;
}

/* A goblin reacts to what happens around it, then three wolves act as a pack. */
static bool run_enemies(QcoreDirector *director, bool storm) {
    static const struct {
        const char *text;
        int32_t kind;
        double magnitude;
    } turns[] = {
        {"hears a noise", QCORE_EVENT_NOISE_HEARD, 0.5},
        {"sees the player", QCORE_EVENT_PLAYER_NEAR, 1.0},
        {"is hit", QCORE_EVENT_DAMAGED, 1.0},
    };
    static const char *const wolves[] = {"wolf:1", "wolf:2", "wolf:3"};
    const double wary[] = {0.4, 0.2, 0.1, 0.3};
    int32_t pack[COUNT(wolves)];

    /* A storm makes the goblin act less on what it notices. */
    if (!ok("set_disposition",
            qcore_director_set_disposition(director, "goblin", wary, COUNT(wary)))
        || !ok("set_decoherence",
               qcore_director_set_decoherence(director, "goblin", storm ? 0.4 : 0.0))) {
        return false;
    }
    for (size_t i = 0; i < COUNT(turns); i++) {
        double p[COUNT(INTENTS)];
        int32_t intent = 0;
        if (!ok("push_event", qcore_director_push_event(director, "goblin", turns[i].kind,
                                                        turns[i].magnitude))
            || !ok("intent_distribution",
                   qcore_director_intent_distribution(director, "goblin", p, COUNT(p)))
            || !ok("decide", qcore_director_decide(director, "goblin", &intent))) {
            return false;
        }
        printf("goblin %s: %s (chance %.2f)\n", turns[i].text, INTENTS[intent], p[intent]);
    }

    /* Each wolf copies the first one with probability 0.7. */
    if (!ok("decide_pack",
            qcore_director_decide_pack(director, "wolves", wolves, COUNT(wolves), 0.7, pack,
                                       COUNT(pack)))) {
        return false;
    }
    printf("wolves:");
    for (size_t i = 0; i < COUNT(pack); i++) {
        printf(" %s", INTENTS[pack[i]]);
    }
    printf("\n");
    return true;
}

static bool open_chest(QcoreDirector *director, bool riches) {
    /* From the most common to the rarest; the director returns the index. */
    static const char *const items[] = {"bread", "potion", "sword", "crown"};
    const double weights[] = {0.55, 0.25, 0.15, 0.05};
    uint32_t item = 0;

    if (!ok("roll_loot",
            qcore_director_roll_loot(director, "chest:1", weights, COUNT(weights),
                                     riches ? 0.8 : 0.0, &item))) {
        return false;
    }
    printf("chest: %s\n", items[item]);
    return true;
}

/* Replays the log as a server would, then again with its last result changed. */
static bool check_log(QcoreDirector *director) {
    uint64_t lines = 0, decisions = 0, error_line = 0;
    size_t len = 0;
    char *log = NULL;
    bool passed = false;

    /* The first call only asks for the length; the NUL needs one byte more. */
    int32_t status = qcore_director_log(director, NULL, 0, &len);
    if (status != QCORE_BUFFER_TOO_SMALL) {
        fprintf(stderr, "log gave status %" PRId32 " for its length\n", status);
        return false;
    }
    log = malloc(len + 1);
    if (log == NULL) {
        fprintf(stderr, "out of memory\n");
        return false;
    }
    if (ok("log", qcore_director_log(director, log, len + 1, &len))
        && ok("replay", qcore_director_replay(log, len, &lines, &decisions, &error_line))) {
        printf("replay: %" PRIu64 " lines, %" PRIu64 " decisions\n", lines, decisions);

        /* The log ends with the index of the chest's item and a newline. */
        log[len - 2] = log[len - 2] == '3' ? '0' : '3';
        status = qcore_director_replay(log, len, &lines, &decisions, &error_line);
        passed = status == QCORE_REPLAY_MISMATCH;
        if (passed) {
            printf("changed log: refused at line %" PRIu64 "\n", error_line);
        } else {
            fprintf(stderr, "the changed log gave status %" PRId32 "\n", status);
        }
    }
    free(log);
    return passed;
}

int main(void) {
    QcoreDirector *director = NULL;
    bool storm = false, riches = false, passed = false;

    if (qcore_abi_version() != QCORE_ABI_VERSION) {
        fprintf(stderr, "the library does not match qcore.h\n");
        return EXIT_FAILURE;
    }
    if (ok("director_new", qcore_director_new(42, &director))) {
        passed = make_floor(director, &storm, &riches) && run_enemies(director, storm)
              && open_chest(director, riches) && check_log(director);
    }
    qcore_director_free(director); /* NULL is accepted */
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

prints

<!-- output: examples/c-director/director.c -->
```text
floor 1: storm=yes fog=yes riches=yes, map seed 08544f7b63c78fb3
goblin hears a noise: patrol (chance 0.29)
goblin sees the player: ambush (chance 0.25)
goblin is hit: flee (chance 0.40)
wolves: patrol flee patrol
chest: crown
replay: 14 lines, 6 decisions
changed log: refused at line 14
```

Build and run it:

```bash
cc -std=c11 -Wall -Wextra -I bindings/c/include examples/c-director/director.c -L bindings/c/target/release -lqcore_c -Wl,-rpath,"$PWD/bindings/c/target/release" -o bindings/c/target/c-director
bindings/c/target/c-director
```

## Rules

The top of `qcore.h` states the rules in full. The ones a game meets first:

- **Version.** Compare `qcore_abi_version()` with `QCORE_ABI_VERSION` before any other
  call, and stop when they differ.
- **Status codes.** Functions return `QCORE_OK` or an error code and write results through
  pointers. `qcore_last_error` gives the message of the last failed call on the same
  thread. A refused call changes nothing: no random draw, event or log line is used up.
- **Handles.** Every `new` needs its `free`. A handle may move between threads, but only
  one thread at a time may use it.
- **Buffers.** The caller owns them. For text and state vectors, a NULL buffer with
  capacity 0 asks for the size and returns `QCORE_BUFFER_TOO_SMALL`. A text buffer needs
  one byte more than the size, for the NUL.
- **Unloading.** Do not unload the library: its worker threads live until the process
  ends.

## The functions

| Functions | What they do |
|---|---|
| `qcore_abi_version`, `qcore_version`, `qcore_last_error` | Versions and the last error's message |
| `qcore_session_new`, `_free`, `_num_qubits` | A live state of up to 20 qubits |
| `qcore_session_new_mixed`, `_fade` | A state of up to 10 qubits whose certainty fades with time |
| `qcore_session_apply_gate`, `_rotate`, `_rotate_if`, `_measure`, `_reset` | Eleven gates, four rotations by an angle, the same only where chosen qubits are 1; measurement and reset |
| `qcore_session_prepare`, `_link` | Odds set directly, and two things that agree in a chosen share of cases |
| `qcore_session_odds`, `_correlation`, `_wave` | Odds of chosen qubits, how strongly two are linked, and whether two ways will add up or cancel |
| `qcore_session_entanglement`, `_entanglement_with_rest` | How entangled two qubits are, or one with all the others, from 0 to 1 |
| `qcore_session_fork`, `_save`, `_restore` | A copy to look ahead with, and the state as bytes |
| `qcore_session_probability`, `_probabilities`, `_amplitudes` | Exact values, without collapsing the state |
| `qcore_director_new`, `_free`, `_run_seed`, `_stream_seed` | A director for a run seed, and seeds for the game's own choices |
| `qcore_director_set_disposition`, `_set_decoherence`, `_decoherence`, `_push_event` | What the next decision of a key depends on |
| `qcore_director_intent_distribution`, `_decide`, `_decide_pack` | Exact intent probabilities, and decisions |
| `qcore_director_generate_world`, `_roll_loot` | World factors and loot |
| `qcore_director_log`, `qcore_director_replay`, `qcore_director_from_log` | The log, its check, and a director continued from it |

[Making a game with QCoreSession](godot-games.md) explains the session functions with a game in
mind. The names there are those of the Godot class, and the C functions do the same. This
program sets up a link and reads a wave:

<!-- example: bindings/c/examples/two_ways.c -->
```c
/* A thief takes two corridors at once, and a camera notes which one. */
#include <stdio.h>

#include "qcore.h"

int main(void) {
    const uint32_t corridor = 0, camera = 1; /* qubits */
    const double right[] = {0.5, 0.8, 1.0};  /* how often the camera is right */

    if (qcore_abi_version() != QCORE_ABI_VERSION) return 1;
    for (int i = 0; i < 3; i++) {
        QcoreSession *session = NULL;
        double x = 0, y = 0, odds[2] = {0, 0};
        if (qcore_session_new(2, 7, &session) != QCORE_OK) return 1;
        int ok = qcore_session_apply_gate(session, QCORE_GATE_H, &corridor, 1) == QCORE_OK
              && qcore_session_link(session, corridor, camera, right[i]) == QCORE_OK
              /* Tells the odds of the left before the corridors meet. */
              && qcore_session_wave(session, &corridor, 1, &x, &y) == QCORE_OK
              && qcore_session_apply_gate(session, QCORE_GATE_H, &corridor, 1) == QCORE_OK
              && qcore_session_odds(session, &corridor, 1, odds, 2) == QCORE_OK;
        qcore_session_free(session);
        if (!ok) return 1;
        printf("camera %.0f%%: left %.0f%%, met %.0f%%\n", 100 * right[i], 50 * (1 + x),
               100 * odds[0]);
    }
    return 0;
}
```

prints

<!-- output: bindings/c/examples/two_ways.c -->
```text
camera 50%: left 100%, met 100%
camera 80%: left 90%, met 90%
camera 100%: left 50%, met 50%
```

The first session example is in the [binding's README](../../bindings/c/README.md).

Two helpers of the Rust director are not in the header:

- `strength_for`: for a factor with one incoming link, the strength that gives it
  probability `p` when the link's source is 1 is `(asin(√p) − asin(√prior)) · 2/π`.
- `luck_with_world`: add the bonus to the luck when the factor is 1, and clamp the sum to
  −1..1.

## Saving a session

`qcore_session_save` writes the state and its generator as bytes, `16 * 2^n + 52` of them, or
`16 * 4^n + 52` for a mixed session. Repeating a call after `qcore_session_restore` gives the
same outcome, so a player cannot reload until luck turns. The bytes load in later Q-Core
versions, in the Godot extension and in the JavaScript module. Damaged bytes give
`QCORE_SAVE_FORMAT`.

## Saving and checking a run

Store the log as bytes together with its length, and pass both to
`qcore_director_replay`; that call needs no director. Its status tells a game what is
wrong:

| Status | Meaning |
|---|---|
| `QCORE_REPLAY_FORMAT` | The log is damaged |
| `QCORE_REPLAY_VERSION` | Another Q-Core version wrote it, so it cannot be checked |
| `QCORE_REPLAY_MISMATCH` | A result does not follow from the seed and the calls before it |

`error_line` is the line of the error, counted from 1, or 0 when it has none. What a log
proves is described in [Log and replay](director.md#log-and-replay).

## Limits

- No circuit puzzle, OpenQASM input, `run` and counts, noise models, or matrix-product and
  stabilizer engines.
- No Unity package. The types were chosen so that C# can call the functions directly, but
  nobody has tried it.
- The ABI may change between Q-Core versions; `QCORE_ABI_VERSION` tells when it did.
- CI builds the library and runs the example on Linux x86-64 only.

Next: [In a web browser](web.md).
