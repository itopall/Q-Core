# Quantum director in C

One dungeon floor run by the quantum director through the C ABI
([`bindings/c`](../../bindings/c)): the floor's conditions, a goblin that reacts to
events, a wolf pack and a chest. The program then replays the log, and shows that a
changed log is refused. It uses only the public header, `qcore.h`.

It needs a Rust toolchain and a C11 compiler. Only Linux x86-64 has been tested. From the
repository root:

```bash
cargo build --release --manifest-path bindings/c/Cargo.toml
cc -std=c11 -Wall -Wextra -Werror -pedantic -I bindings/c/include examples/c-director/director.c -L bindings/c/target/release -lqcore_c -Wl,-rpath,"$PWD/bindings/c/target/release" -o bindings/c/target/c-director
bindings/c/target/c-director
```

The output is the same on every run: [`director.expected.txt`](director.expected.txt).
`cargo test --manifest-path bindings/c/Cargo.toml` compiles the program, runs it under
AddressSanitizer on Linux and compares its output with that file.

After changing the program, write its new output to `director.expected.txt`, then update
the [guide page](../../docs/guide/c.md) with `tools/sync_guide.py`.
