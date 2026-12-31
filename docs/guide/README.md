# Q-Core user guide

Q-Core is a classical quantum-circuit simulator with a Python module (`qcore`), a
Rust library, Godot and C bindings for games, and a JavaScript module. This guide shows
how to use it; the design decisions behind it are in [docs/DESIGN.md](../DESIGN.md).

1. [Install](install.md) — the Python wheel, or a build from source
2. [Circuits, counts and seeds](circuits.md) — build a circuit, sample it, read the
   results, parameters, reproducibility
3. [Choosing a backend](backends.md) — state vector, stabilizer, matrix-product
   state, density matrix, `method="auto"`
4. [Expectation values](expectation.md) — exact values, the shot-based estimator, wide
   circuits by Pauli propagation, gradients, optimizers
5. [Noise](noise.md) — gate, readout and idle errors, as in Qiskit Aer
6. [Interactive sessions](sessions.md) — step-by-step programs and games
7. [OpenQASM 3 and Qiskit](qasm.md) — import, export, the supported subset
8. [Algorithms](algorithms.md) — Simon, amplitude estimation, order finding and Shor,
   Trotter circuits and phase estimation
9. [Games in Godot](godot.md) — the Godot 4 extension and a circuit-puzzle campaign
   with noisy levels
10. [Making a game with QCoreSession](godot-games.md) — add the extension to your own Godot
    project, and which call does what
11. [Quantum director](director.md) — enemy intent, packs, decoherence, world
    generation, loot and replay logs in Rust and Godot
12. [A dungeon run by the director](dungeon.md) — a playable Godot roguelike whose
    enemies, floors and loot come from the director, with replay and cheat checks
13. [Games through C](c.md) — the shared library and `qcore.h`, with a director example
14. [In a web browser](web.md) — the dungeon as a page to play, and the JavaScript module
15. [Rust](rust.md) — the same features from the Rust crates
16. [Limitations](limitations.md) — what Q-Core does not do

Every Python, Rust, C and JavaScript block in this guide is a copy of a file in
[`bindings/python/examples/`](../../bindings/python/examples), a crate's `examples/`
folder, [`examples/c-director/`](../../examples/c-director) or
[`bindings/wasm/examples/`](../../bindings/wasm/examples), and every output shown is
what that file prints. `bindings/python/tests/test_examples.py`, the crates'
`tests/examples.rs`, `bindings/c/tests/c_program.rs` and `bindings/wasm/tests/node.rs` run
them, so the guide
cannot drift from the code. The GDScript example in
[`examples/godot-puzzle/guide/`](../../examples/godot-puzzle/guide) is checked the same way by
that project's headless check; other GDScript snippets are not run. After changing an example, rewrite the blocks with
`.venv-fixtures/bin/python -I tools/sync_guide.py`.

Run an example from the repository root:

```bash
python bindings/python/examples/first_circuit.py
cargo run -p qcore-rt --example bell
```
