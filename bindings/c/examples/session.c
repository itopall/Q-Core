/* Measures the two halves of a Bell pair. */
#include <stdio.h>

#include "qcore.h"

int main(void) {
    QcoreSession *session = NULL;
    const uint32_t control = 0, pair[2] = {0, 1};
    uint8_t a = 0, b = 0;

    if (qcore_abi_version() != QCORE_ABI_VERSION) return 1;
    if (qcore_session_new(2, 7, &session) != QCORE_OK) return 1;
    int ok = qcore_session_apply_gate(session, QCORE_GATE_H, &control, 1) == QCORE_OK
          && qcore_session_apply_gate(session, QCORE_GATE_CX, pair, 2) == QCORE_OK
          && qcore_session_measure(session, 0, &a) == QCORE_OK
          && qcore_session_measure(session, 1, &b) == QCORE_OK;
    if (ok) printf("%d %d\n", a, b); /* always equal */
    qcore_session_free(session);
    return ok ? 0 : 1;
}
