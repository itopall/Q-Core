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
