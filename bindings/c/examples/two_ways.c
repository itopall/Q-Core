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
