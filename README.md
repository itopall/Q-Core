# Q-Core

A general-purpose quantum "core" written in Rust: a small, stable kernel
(circuit IR + execution + results) with pluggable simulation backends, meant to
serve algorithms, simulations and games alike.

Q-Core is a **classical simulator**. It offers no quantum speed-up; state-vector
memory grows as 2^n (about 16 GiB for 30 qubits at complex128).

## Layout

| Crate | Role |
|---|---|
| `qcore-ir` | Circuit IR — the instruction-set contract |
| `qcore-sim` | Backends behind a `Backend` trait (state vector first) |
| `qcore-rt` | Runtime: `run(circuit, shots, seed) -> Counts` |
| `qcore-algo` | Reference algorithms used as correctness tests |

See [docs/DESIGN.md](docs/DESIGN.md) for decisions and milestones.

## Build

```bash
cargo test --workspace
```

## Qiskit Aer reference fixtures

`crates/qcore-algo/tests/aer_fixtures.rs` compares Q-Core state vectors with
`fixtures/aer/m1_statevectors.json`. The JSON is committed, so `cargo test` needs
no Python. To regenerate it (versions pinned in `tools/requirements-fixtures.txt`):

```bash
python3 -m venv .venv-fixtures
.venv-fixtures/bin/python -m pip install -r tools/requirements-fixtures.txt
.venv-fixtures/bin/python -I tools/gen_aer_fixtures.py
```
