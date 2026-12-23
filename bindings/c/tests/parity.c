/*
 * Runs a fixed script through qcore.h and prints every result; tests/c_program.rs runs
 * the same script on the Rust API and compares the text.
 *
 *   parity plain    the script
 *   parity refused  the script with refused calls before every step: same output
 *   parity leak     the script without the last free (for AddressSanitizer)
 */
#include <inttypes.h>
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
    double value = 0;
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
    CHECK(qcore_session_apply_gate(session, 7, zero, 1), QCORE_INVALID_ARGUMENT);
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

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "plain";
    char text[16];
    size_t needed = 0;
    if (qcore_abi_version() != QCORE_ABI_VERSION) {
        return 5;
    }
    CHECK(qcore_version(text, sizeof text, &needed), QCORE_OK);
    printf("version %s %d\n", text, needed == strlen(text));

    run_script(1, strcmp(mode, "refused") == 0, 0);
    run_script(3, strcmp(mode, "refused") == 0, 0);
    /* Above the 16 qubits from which the kernels run in parallel. */
    run_script(17, strcmp(mode, "refused") == 0, strcmp(mode, "leak") == 0);
    qcore_session_free(NULL);
    return 0;
}
