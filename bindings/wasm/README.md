# Q-Core for WebAssembly (`bindings/wasm`)

A JavaScript module with TypeScript types over the interactive `Session` and the quantum
`Director` with its replay log, for web pages and Node. The design is in
[`docs/webassembly.md`](../../docs/webassembly.md).

The crate has its own `[workspace]` and `Cargo.lock`, like the other bindings. It has been
tested in Node only, not yet in a browser.

## Build

Install the compiler target and the `wasm-bindgen` tool once. The tool must have exactly the
version that `Cargo.toml` names, 0.2.131:

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.131 --locked
```

The project's [releases](https://github.com/wasm-bindgen/wasm-bindgen/releases/tag/0.2.131)
have prebuilt binaries as well. From the repository root:

```bash
cargo build --release --target wasm32-unknown-unknown --manifest-path bindings/wasm/Cargo.toml
wasm-bindgen --target web --out-dir bindings/wasm/pkg bindings/wasm/target/wasm32-unknown-unknown/release/qcore_wasm.wasm
```

`bindings/wasm/pkg` then holds `qcore_wasm.js`, `qcore_wasm_bg.wasm` and the types. Git
ignores it.

## Use

[`examples/director.mjs`](examples/director.mjs) and [`examples/session.mjs`](examples/session.mjs)
are longer examples for Node, shown in the [user guide](../../docs/guide/web.md).

```js
import init, { Session, Director } from "./pkg/qcore_wasm.js";

await init(); // loads qcore_wasm_bg.wasm from beside the script

const session = new Session(2, 7n);
session.applyGate("H", [0]);
session.applyGate("CX", [0, 1]);
console.log(session.measure(0), session.measure(1)); // always equal
session.free();

const director = new Director(12n);
director.setDisposition("rat", [0.6, 0.2, 0.15, 0.05]);
director.pushEvent("rat", "PlayerNear", 0.9);
console.log(director.decide("rat")); // "Patrol", "Chase", "Flee" or "Ambush"
Director.replay(director.log()); // throws when the log does not reproduce
director.free();
```

Browsers load modules and `.wasm` files only from a server, not from a page opened from
disk.

- **Seeds are `BigInt`s** (`7n`), because a JavaScript number cannot hold every 64-bit seed.
- **At most 20 qubits**, and 10 in a session made with `Session.mixed`. Qubit `q` is bit `q` of an index into `probabilities()`.
- **Nothing is converted.** An argument of the wrong type is refused, even `"1"` for `1`.
- **A refused call throws** an `Error` with a `code`, such as `"QCORE_INVALID_ARGUMENT"`, and
  leaves the object as it was. A `prepare` or `link` refused because a qubit is in use has read
  the state, which can change later amplitudes by rounding, as `probability` can. The type `QcoreError` lists the codes. A replay error also has
  a `line` when the log has a bad one.
- **`save()`** returns a `Uint8Array` for `Session.restore`. Repeating a call after a restore
  gives the same outcome.
- **`free()`** releases an object's memory. A call after it throws an error without a `code`.
- **A `RuntimeError`** means that the module trapped, which is a bug in Q-Core. Do not use
  the module again before reloading it, and keep the seed or the log outside it.

One build gives the same bits everywhere. Decisions equal the native library's in the tests,
but amplitudes may differ in the last bits (`docs/webassembly.md` D5).

## Checks

```bash
cargo test --manifest-path bindings/wasm/Cargo.toml
cargo clippy --manifest-path bindings/wasm/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path bindings/wasm/Cargo.toml --check
```

The tests build the package and run it in Node, so they need the target, the tool and Node
20 or newer; without them they fail. `WASM_BINDGEN` and `NODE` name other programs than
`wasm-bindgen` and `node`.
