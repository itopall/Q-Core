/*
 * Runs the example named by EXAMPLE on a thread of its own. A finished call can leave a
 * copy of a handle on the stack, and LeakSanitizer takes it for a live pointer, so a
 * missing `free` would go unreported; the stack of a finished thread is not searched.
 * tests/c_program.rs builds this with AddressSanitizer.
 */
#include <pthread.h>

#define main example_main
#include EXAMPLE
#undef main

static int status = 1;

static void *run_example(void *unused) {
    status = example_main();
    return unused;
}

int main(void) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, run_example, NULL) != 0
        || pthread_join(thread, NULL) != 0) {
        return 1;
    }
    return status;
}
