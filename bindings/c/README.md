# Q-Core C ABI (`bindings/c`)

A shared library (`qcore_c`) and a C header, [`include/qcore.h`](include/qcore.h), for
engines and languages without a Rust binding. It covers the interactive `Session`; the
director follows (`docs/c-abi.md`, "Delivery"). The rules for handles, buffers, errors and
threads are at the top of the header.

The crate has its own `[workspace]` and `Cargo.lock`, like the other bindings. Only Linux
x86-64 has been tested.

## Build and use

From the repository root:

```bash
cargo build --release --manifest-path bindings/c/Cargo.toml
```

The library is written to `bindings/c/target/release/` (`libqcore_c.so` on Linux). Compile
with `-I bindings/c/include` and link with `-L bindings/c/target/release -lqcore_c`.

```c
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
    if (ok) printf("%d %d\n", a, b); /* a Bell pair: always equal */
    qcore_session_free(session);
    return ok ? 0 : 1;
}
```

## The header

`qcore.h` is generated from the Rust source by `cbindgen` 0.29.4. Never edit it by hand.
Install the tool once:

```bash
cargo install cbindgen --version 0.29.4 --locked
```

After a change to an exported function, a constant or its documentation, run in
`bindings/c`:

```bash
cbindgen --config cbindgen.toml --crate qcore-c --lockfile Cargo.lock --output include/qcore.h
```

Adding `--verify` checks the committed file instead of writing it. The tool prints
`Skip qcore-c::_`, which is harmless.

## Checks

```bash
cargo test --manifest-path bindings/c/Cargo.toml
cargo clippy --manifest-path bindings/c/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/c/Cargo.toml --check
(cd bindings/c && cbindgen --config cbindgen.toml --crate qcore-c --lockfile Cargo.lock --output include/qcore.h --verify)
```

The tests compile C and C++ programs against the header, so they need `cc` and `c++` (or
`CC` and `CXX`), with AddressSanitizer on Linux. Without a compiler they fail.
