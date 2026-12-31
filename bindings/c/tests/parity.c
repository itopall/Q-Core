/*
 * Runs a fixed script through qcore.h and prints every result; tests/c_program.rs runs
 * the same script on the Rust API and compares the text.
 *
 *   parity plain    the script
 *   parity refused  the script with refused calls before every step: same output
 *   parity leak-session, parity leak-director
 *                   the script without the last free of that handle (for AddressSanitizer)
 *   parity replay F the result of replaying the log in file F, and nothing else
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qcore.h"

#define CHECK(call, expected)                                                       \
    do {                                                                            \
        int32_t status_ = (call);                                                   \
        if (status_ != (expected)) {                                                \
            fprintf(stderr, "%s:%d: %s gave %" PRId32 "\n", __FILE__, __LINE__,     \
                    #call, status_);                                                \
            exit(2);                                                                \
        }                                                                           \
    } while (0)

static void print_double(const char *name, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    printf("%s %016" PRIx64 "\n", name, bits);
}

/* Every call here must fail and leave the session as it was. */
static void refused_calls(QcoreSession *session, uint32_t n) {
    const uint32_t outside[1] = {n};
    const uint32_t same[2] = {0, 0};
    const uint32_t zero[1] = {0};
    size_t dim = (size_t)1 << n, needed = 0;
    double value = 0, one = 1, odds[2];
    uint8_t bit = 0;
    double *small = malloc(2 * dim * sizeof *small);
    if (small == NULL) {
        exit(3);
    }

    CHECK(qcore_session_probabilities(session, NULL, 0, &needed), QCORE_BUFFER_TOO_SMALL);
    if (needed != dim) {
        exit(4);
    }
    CHECK(qcore_session_probabilities(session, small, dim - 1, &needed),
          QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_session_amplitudes(session, small, 2 * dim - 1, &needed),
          QCORE_BUFFER_TOO_SMALL);
    if (needed != 2 * dim) {
        exit(4);
    }
    free(small);
    CHECK(qcore_session_probabilities(session, NULL, dim, &needed), QCORE_NULL_POINTER);
    CHECK(qcore_session_probabilities(session, &value, 1, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_measure(session, n, &bit), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_measure(session, 0, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_reset(session, n), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_probability(session, n, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_probability(session, 0, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_num_qubits(session, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_apply_gate(session, QCORE_GATE_H, outside, 1),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_apply_gate(session, QCORE_GATE_CX, same, 2), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_apply_gate(session, QCORE_GATE_CX, zero, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_apply_gate(session, 11, zero, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_apply_gate(session, QCORE_GATE_SWAP, same, 2), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate(session, QCORE_ROTATION_RX, n, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate(session, 4, 0, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate(session, QCORE_ROTATION_RX, 0, NAN), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, zero, 1, n, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, outside, 1, 0, 1),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, zero, 1, 0, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, same, 2, 1, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, zero, 0, 1, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, 4, zero, 1, 1, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RX, zero, 1, 1, NAN), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RX, NULL, 1, 1, 1), QCORE_NULL_POINTER);
    CHECK(qcore_session_entanglement(session, 0, n, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_entanglement(session, n, 0, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_entanglement(session, 1, 1, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_entanglement(session, 0, 1, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_entanglement(NULL, 0, 1, &value), QCORE_NULL_POINTER);
    CHECK(qcore_session_entanglement_with_rest(session, n, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_entanglement_with_rest(session, 0, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_prepare(session, outside, 1, &one, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_prepare(session, same, 2, &one, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_prepare(session, zero, 1, &value, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_prepare(session, zero, 1, NULL, 1), QCORE_NULL_POINTER);
    CHECK(qcore_session_link(session, 0, 0, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_link(session, 0, n, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_odds(session, zero, 1, odds, 1), QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_session_odds(session, zero, 1, NULL, 2), QCORE_NULL_POINTER);
    CHECK(qcore_session_odds(session, outside, 1, odds, 2), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_correlation(session, 0, 0, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_correlation(session, n, 0, &value), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_wave(session, same, 2, &value, &one), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_wave(session, zero, 1, &value, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_fade(session, n, 0.5), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_session_fork(session, 1, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_session_save(session, NULL, 0, &needed), QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_session_save(session, &bit, 1, &needed), QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_session_apply_gate(session, QCORE_GATE_H, NULL, 1), QCORE_NULL_POINTER);
}

static void run_script(uint32_t n, int refuse, int leak) {
    QcoreSession *session = NULL;
    uint32_t width = 0;
    size_t dim = (size_t)1 << n, needed = 0;
    double *values = malloc(2 * dim * sizeof *values);
    if (values == NULL) {
        exit(3);
    }
    CHECK(qcore_session_new(n, UINT64_C(0xF23456789ABCDEF0) + n, &session), QCORE_OK);
    CHECK(qcore_session_num_qubits(session, &width), QCORE_OK);
    printf("qubits %" PRIu32 "\n", width);

    for (uint32_t i = 0; i < 90; i++) {
        uint32_t a = (5 * i + 1) % n;
        int32_t gate = i % 3 == 0 ? QCORE_GATE_H : (int32_t)(i % 7);
        uint8_t bit = 9;
        double p = -1;
        if (refuse) {
            refused_calls(session, n);
        }
        if (gate < QCORE_GATE_CX) {
            CHECK(qcore_session_apply_gate(session, gate, &a, 1), QCORE_OK);
        } else if (n > 1) {
            uint32_t pair[2] = {a, (a + 1 + i % (n - 1)) % n};
            CHECK(qcore_session_apply_gate(session, gate, pair, 2), QCORE_OK);
        }
        if (i % 11 == 10) {
            CHECK(qcore_session_probability(session, a, &p), QCORE_OK);
            print_double("p", p);
        }
        if (i % 29 == 28) {
            CHECK(qcore_session_measure(session, a, &bit), QCORE_OK);
            printf("bit %d\n", bit);
        }
        if (i % 41 == 40) {
            CHECK(qcore_session_reset(session, a), QCORE_OK);
        }
    }

    CHECK(qcore_session_probabilities(session, values, dim, &needed), QCORE_OK);
    for (size_t i = 0; i < needed; i++) {
        print_double("prob", values[i]);
    }
    CHECK(qcore_session_amplitudes(session, values, 2 * dim, &needed), QCORE_OK);
    for (size_t i = 0; i < needed; i++) {
        print_double("amp", values[i]);
    }
    for (uint32_t q = 0; q < n; q++) {
        uint8_t bit = 9;
        CHECK(qcore_session_measure(session, q, &bit), QCORE_OK);
        printf("bit %d\n", bit);
    }
    free(values);
    if (!leak) {
        qcore_session_free(session);
    }
}

static void print_reads(QcoreSession *session) {
    static const uint32_t pair[2] = {2, 0}, ways[3] = {0, 3, 1};
    double odds[4], correlation, x, y;
    CHECK(qcore_session_odds(session, pair, 2, odds, 4), QCORE_OK);
    for (size_t i = 0; i < 4; i++) {
        print_double("odds", odds[i]);
    }
    CHECK(qcore_session_correlation(session, 0, 3, &correlation), QCORE_OK);
    print_double("correlation", correlation);
    for (uint32_t a = 0; a < 2; a++) {
        CHECK(qcore_session_entanglement(session, a, 3 - a, &x), QCORE_OK);
        print_double("entanglement", x);
    }
    for (size_t k = 1; k <= 3; k++) {
        CHECK(qcore_session_wave(session, ways, k, &x, &y), QCORE_OK);
        print_double("x", x);
        print_double("y", y);
    }
}

/* What a game does with a session: odds, links, waves, a look ahead, a save, a fade. */
static void run_game(int mixed, int refuse) {
    static const int32_t gates[4] = {QCORE_GATE_Y, QCORE_GATE_SDG, QCORE_GATE_TDG,
                                     QCORE_GATE_SWAP};
    static const uint32_t rooms[2] = {2, 0}, pair[2] = {1, 2}, odd[2] = {1, 3};
    static const double weights[3] = {5, 3, 2};
    uint8_t bytes[52 + 16 * 256], bit = 9;
    size_t needed = 0;
    double rest = 0;
    for (uint64_t seed = 0; seed < 16; seed++) {
        QcoreSession *session = NULL, *copy = NULL;
        CHECK(mixed ? qcore_session_new_mixed(4, seed, &session)
                    : qcore_session_new(4, seed, &session),
              QCORE_OK);
        if (refuse) {
            refused_calls(session, 4);
        }
        CHECK(qcore_session_prepare(session, rooms, 2, weights, 3), QCORE_OK);
        CHECK(qcore_session_link(session, 0, 3, 0.85), QCORE_OK);
        CHECK(qcore_session_link(session, 0, 1, 1), QCORE_OK);
        if (refuse) {
            refused_calls(session, 4);
        }
        for (int32_t rotation = QCORE_ROTATION_RX; rotation <= QCORE_ROTATION_P; rotation++) {
            CHECK(qcore_session_rotate(session, rotation, (uint32_t)rotation, 0.3 * (rotation + 1)),
                  QCORE_OK);
        }
        for (size_t i = 0; i < 4; i++) {
            CHECK(qcore_session_apply_gate(session, gates[i], pair, i < 3 ? 1 : 2), QCORE_OK);
        }
        CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RY, rooms + 1, 1, 2, 0.7), QCORE_OK);
        CHECK(qcore_session_rotate_if(session, QCORE_ROTATION_RX, odd, 2, 2, 1.9), QCORE_OK);
        if (mixed) {
            CHECK(qcore_session_fade(session, 3, 0.25), QCORE_OK);
            CHECK(qcore_session_entanglement_with_rest(session, 2, &rest), QCORE_ENGINE_ERROR);
        } else {
            CHECK(qcore_session_fade(session, 3, 0.25), QCORE_ENGINE_ERROR);
            CHECK(qcore_session_entanglement_with_rest(session, 2, &rest), QCORE_OK);
            print_double("rest", rest);
        }
        print_reads(session);

        CHECK(qcore_session_fork(session, seed + 100, &copy), QCORE_OK);
        for (uint32_t q = 0; q < 4; q++) {
            CHECK(qcore_session_measure(copy, q, &bit), QCORE_OK);
            printf("fork %d\n", bit);
        }
        qcore_session_free(copy);

        CHECK(qcore_session_save(session, bytes, sizeof bytes, &needed), QCORE_OK);
        printf("save");
        for (size_t i = 0; i < needed; i++) {
            printf(" %02x", bytes[i]);
        }
        printf("\n");
        CHECK(qcore_session_restore(bytes, needed, &copy), QCORE_OK);
        print_reads(copy);
        for (uint32_t q = 0; q < 4; q++) {
            CHECK(qcore_session_measure(copy, q, &bit), QCORE_OK);
            printf("restored %d\n", bit);
        }
        qcore_session_free(copy);
        qcore_session_free(session);
    }
}

#define COUNT(array) (sizeof(array) / sizeof *(array))

static const char *const KEYS[4] = {"goblin", "orc", "\xc5\x9f" "aman", "imp"};

/* Every call here must fail and leave the director as it was. */
static void refused_director_calls(QcoreDirector *d, const char *key) {
    const char *const bad = "\xff", *const spaced = "a b";
    const char *const members[3] = {KEYS[0], KEYS[1], KEYS[2]};
    const char *const bad_members[2] = {KEYS[0], bad};
    const char *const null_members[2] = {KEYS[0], NULL};
    const char *const twice[2] = {"fog", "fog"};
    const double w[4] = {1, 1, 1, 1}, zero[4] = {0, 0, 0, 0};
    const uint32_t from[1] = {0}, to[1] = {1}, outside[1] = {3};
    const double strength[1] = {0.5};
    double p[4];
    int32_t intents[4], intent;
    uint32_t item;
    uint8_t bits[3];
    char text[8];
    size_t needed = 0;

    CHECK(qcore_director_set_disposition(d, key, w, 3), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_set_disposition(d, key, zero, 4), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_set_disposition(d, bad, w, 4), QCORE_INVALID_UTF8);
    CHECK(qcore_director_set_decoherence(d, key, 1.5), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_push_event(d, key, 5, 1), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_push_event(d, key, QCORE_EVENT_DAMAGED, 4.5),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_intent_distribution(d, key, p, 3), QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_director_decide(d, key, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_director_decide(d, spaced, &intent), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_decide_pack(d, "pack", members, 3, 0.5, intents, 2),
          QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_director_decide_pack(d, "pack", members, 3, 0.5, NULL, 3),
          QCORE_NULL_POINTER);
    CHECK(qcore_director_decide_pack(d, "pack", bad_members, 2, 0.5, intents, 4),
          QCORE_INVALID_UTF8);
    CHECK(qcore_director_decide_pack(d, "pack", null_members, 2, 0.5, intents, 4),
          QCORE_NULL_POINTER);
    CHECK(qcore_director_decide_pack(d, "pack", members, 3, 1.5, intents, 4),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_generate_world(d, "w", members, w, 3, from, to, strength, 1, bits, 2),
          QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_director_generate_world(d, "w", members, w, 3, from, outside, strength, 1,
                                        bits, 3),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_generate_world(d, "w", twice, w, 2, NULL, NULL, NULL, 0, bits, 3),
          QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_generate_world(d, "w", members, w, 3, from, NULL, strength, 1,
                                        bits, 3),
          QCORE_NULL_POINTER);
    CHECK(qcore_director_roll_loot(d, key, w, 3, 0, &item), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_roll_loot(d, key, w, 4, 2, &item), QCORE_INVALID_ARGUMENT);
    CHECK(qcore_director_roll_loot(d, key, w, 4, 0, NULL), QCORE_NULL_POINTER);
    CHECK(qcore_director_log(d, NULL, 0, &needed), QCORE_BUFFER_TOO_SMALL);
    CHECK(qcore_director_log(d, text, sizeof text, &needed), QCORE_BUFFER_TOO_SMALL);
}

static void print_world(QcoreDirector *d, const char *key, int linked) {
    static const char *const names[16] = {"storm", "fog", "\xc4\xb1\xc5\x9f\xc4\xb1k", "traps",
                                          "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11",
                                          "f12", "f13", "f14", "f15"};
    const uint32_t from[3] = {0, 2, 1}, to[3] = {1, 1, 3};
    const double strength[3] = {0.5, -0.75, 1.0};
    double priors[16];
    uint8_t bits[16];
    size_t n = linked ? 4 : 16;
    for (size_t i = 0; i < n; i++) {
        priors[i] = (double)(i + 1) / 17.0;
    }
    if (linked) {
        CHECK(qcore_director_generate_world(d, key, names, priors, n, from, to, strength, 3,
                                            bits, n),
              QCORE_OK);
    } else {
        CHECK(qcore_director_generate_world(d, key, names, priors, n, NULL, NULL, NULL, 0,
                                            bits, n),
              QCORE_OK);
    }
    printf("world");
    for (size_t i = 0; i < n; i++) {
        printf(" %d", bits[i]);
    }
    printf("\n");
}

static void run_director_script(int refuse, int leak) {
    static const int32_t kinds[5] = {QCORE_EVENT_NOISE_HEARD, QCORE_EVENT_PLAYER_NEAR,
                                     QCORE_EVENT_DAMAGED, QCORE_EVENT_ALLY_DOWN,
                                     QCORE_EVENT_PLAYER_GONE};
    static const char *const streams[4] = {"map:f1", "", "a b", "\xc5\x9f" "aman"};
    QcoreDirector *d = NULL, *continued = NULL;
    uint64_t seed = 0;
    size_t needed = 0;
    int32_t intent = -1;
    char *text, *copy;

    CHECK(qcore_director_new(UINT64_C(0xF23456789ABCDEF0), &d), QCORE_OK);
    CHECK(qcore_director_run_seed(d, &seed), QCORE_OK);
    printf("seed %016" PRIx64 "\n", seed);
    for (size_t i = 0; i < COUNT(streams); i++) {
        CHECK(qcore_director_stream_seed(d, streams[i], &seed), QCORE_OK);
        printf("stream %016" PRIx64 "\n", seed);
    }

    for (uint32_t i = 0; i < 120; i++) {
        const char *key = KEYS[i % 4];
        double strength = -1;
        if (refuse) {
            refused_director_calls(d, key);
        }
        if (i % 7 == 3) {
            double weights[4];
            for (uint32_t j = 0; j < 4; j++) {
                weights[j] = (double)((i + 3 * j) % 5) / 7.0;
            }
            CHECK(qcore_director_set_disposition(d, key, weights, 4), QCORE_OK);
        }
        if (i % 9 == 4) {
            CHECK(qcore_director_set_decoherence(d, key, (double)(i % 5) / 4.0), QCORE_OK);
        }
        CHECK(qcore_director_decoherence(d, key, &strength), QCORE_OK);
        print_double("decoherence", strength);
        CHECK(qcore_director_push_event(d, key, kinds[i % 5], (double)(i % 13) / 3.0),
              QCORE_OK);
        if (i % 3 == 0) {
            double p[4];
            CHECK(qcore_director_intent_distribution(d, key, p, 4), QCORE_OK);
            for (size_t j = 0; j < 4; j++) {
                print_double("intent", p[j]);
            }
        }
        if (i % 2 == 1) {
            CHECK(qcore_director_decide(d, key, &intent), QCORE_OK);
            printf("decide %" PRId32 "\n", intent);
        }
        if (i % 5 == 2) {
            const char *members[4];
            int32_t intents[4];
            size_t n = 1 + i / 5 % 4;
            for (size_t j = 0; j < n; j++) {
                members[j] = KEYS[(i + 3 * j) % 4];
            }
            CHECK(qcore_director_decide_pack(d, "pack", members, n, (double)(i % 3) / 2.0,
                                             intents, n),
                  QCORE_OK);
            for (size_t j = 0; j < n; j++) {
                printf("member %" PRId32 "\n", intents[j]);
            }
        }
        if (i % 24 == 3) {
            print_world(d, key, 1);
        }
        if (i % 24 == 15) {
            print_world(d, key, 0);
        }
        if (i % 4 == 2) {
            double weights[16];
            uint32_t item = 99;
            size_t n = (size_t)2 << (i / 4 % 4);
            for (size_t j = 0; j < n; j++) {
                weights[j] = 1.0 / (double)(j + 1);
            }
            CHECK(qcore_director_roll_loot(d, key, weights, n, ((double)(i % 5) - 2.0) / 2.0,
                                           &item),
                  QCORE_OK);
            printf("loot %" PRIu32 "\n", item);
        }
    }

    CHECK(qcore_director_log(d, NULL, 0, &needed), QCORE_BUFFER_TOO_SMALL);
    text = malloc(needed + 1);
    if (text == NULL) {
        exit(3);
    }
    CHECK(qcore_director_log(d, text, needed + 1, &needed), QCORE_OK);
    /* A director continued from the log writes the same log. */
    CHECK(qcore_director_from_log(text, needed, &continued, &seed), QCORE_OK);
    copy = malloc(needed + 1);
    if (copy == NULL) {
        exit(3);
    }
    CHECK(qcore_director_log(continued, copy, needed + 1, &needed), QCORE_OK);
    printf("continued %d\n", strcmp(copy, text) == 0);
    CHECK(qcore_director_decide(continued, KEYS[0], &intent), QCORE_OK);
    printf("next %" PRId32 "\n", intent);
    free(copy);
    qcore_director_free(continued);
    printf("log %d\n%s", needed == strlen(text), text);
    free(text);
    if (!leak) {
        qcore_director_free(d);
    }
}

/* Starts from values the library never gives, so an output it leaves alone shows. */
static int replay_file(const char *path) {
    uint64_t lines = 777, decisions = 777, error_line = 777;
    char *text = malloc(1 << 20), message[512];
    size_t len, needed = 0;
    int32_t status;
    FILE *file = fopen(path, "rb");
    if (file == NULL || text == NULL) {
        return 3;
    }
    len = fread(text, 1, 1 << 20, file);
    fclose(file);
    status = qcore_director_replay(text, len, &lines, &decisions, &error_line);
    free(text);
    printf("%" PRId32 " %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", status, lines, decisions,
           error_line);
    CHECK(qcore_last_error(message, sizeof message, &needed), QCORE_OK);
    printf("%s\n", message);
    return 0;
}

/* A finished call can leave a copy of a freed handle on the stack, and LeakSanitizer takes
 * it for a live pointer: without this, a `free` that does nothing goes unreported. */
static void clear_stack(void) {
    volatile unsigned char space[1 << 16];
    for (size_t i = 0; i < sizeof space; i++) {
        space[i] = 0;
    }
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "plain";
    char text[16];
    size_t needed = 0;
    if (argc > 2 && strcmp(mode, "replay") == 0) {
        return replay_file(argv[2]);
    }
    if (qcore_abi_version() != QCORE_ABI_VERSION) {
        return 5;
    }
    CHECK(qcore_version(text, sizeof text, &needed), QCORE_OK);
    printf("version %s %d\n", text, needed == strlen(text));

    run_script(1, strcmp(mode, "refused") == 0, 0);
    run_script(3, strcmp(mode, "refused") == 0, 0);
    /* Above the 16 qubits from which the kernels run in parallel. */
    run_script(17, strcmp(mode, "refused") == 0, strcmp(mode, "leak-session") == 0);
    run_game(0, strcmp(mode, "refused") == 0);
    run_game(1, strcmp(mode, "refused") == 0);
    qcore_session_free(NULL);
    qcore_director_free(NULL);
    /* Last, so that the output ends with the log. */
    run_director_script(strcmp(mode, "refused") == 0, strcmp(mode, "leak-director") == 0);
    clear_stack();
    return 0;
}
