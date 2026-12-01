# Q-Core agent instructions

Q-Core is a general-purpose quantum core in Rust: a small, stable kernel
(circuit IR + execution + results) with pluggable simulation backends, serving
algorithms, simulations and games. It is a classical simulator and claims no
quantum advantage.

## Read first

- `docs/DESIGN.md` — fixed decisions, milestones and their status, known
  follow-ups. It is the single source of project state; do not add a separate
  status file.
- `README.md` — layout, build, fixture regeneration.

## Layout

| Path | Role |
|---|---|
| `crates/qcore-ir` | Circuit IR — the contract every frontend compiles to |
| `crates/qcore-sim` | `Backend` trait, `StateVector`, gate matrices, `SeededRng` |
| `crates/qcore-rt` | `run` / `run_on` → `Counts` |
| `crates/qcore-algo` | Reference algorithms; `tests/aer_fixtures.rs` cross-checks Aer |
| `tools/gen_aer_fixtures.py` | Writes `fixtures/aer/*.json` from Qiskit Aer |

## Invariants — do not change without an explicit decision in `docs/DESIGN.md`

- Qubit `q` is bit `q` of a basis-state index (little-endian, Qiskit ordering).
- Gate matrices and angles follow Qiskit conventions (`Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})`).
- `Counts` bitstrings put the highest clbit first.
- All randomness goes through `qcore_sim::SeededRng`; the same seed must give the
  same counts forever. Do not swap the generator.
- `Circuit::push` validates every op; library code returns errors instead of
  panicking. `expect` only where the value is provably valid, with the reason.

## Workflow

- Default branch: `main`. Never commit or push to it directly.
- One GitHub issue per piece of work (label `enhancement`, `bug` or
  `documentation`), one branch per issue: `<type>/<issue>-<slug>`, created from
  an up-to-date `origin/main` with `--no-track`.
- Changes land through a draft PR that references the issue (`Closes #N`) and
  states what ran locally and what did not. The human owner approves every merge;
  merges are squash merges.
- Commit messages, code comments and docs are in English.

## Verification before any commit

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

There is no CI yet: these local runs are the only check, so report them in the PR.

## Testing conventions

- Compare amplitudes with explicit tolerances (`1e-12` for analytic values,
  `1e-10` against Aer fixtures).
- New algorithms get analytic tests and, where Qiskit has an independent
  implementation, an Aer fixture. Never hand-edit fixture JSON: change
  `tools/gen_aer_fixtures.py` and regenerate (see `README.md`).
- The Qiskit environment lives in `.venv-fixtures/` (git-ignored); versions are
  pinned in `tools/requirements-fixtures.txt`.
- When adding a check that should catch a bug, confirm it fails on a deliberate
  mutation before trusting it.
