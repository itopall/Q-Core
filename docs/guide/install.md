# Install

The Python distribution is `qcore-sim` (the PyPI name `qcore` belongs to an unrelated
project); the module is imported as `qcore`. It needs Python 3.9 or newer and NumPy.

## Python: a wheel from a GitHub release

<!-- Publishing to PyPI is undecided. If qcore-sim is published there, this section
becomes `pip install qcore-sim` and the release wheels a fallback. -->

Q-Core is not published on PyPI or crates.io. Each GitHub release attaches prebuilt
wheels for CPython 3.9–3.14 on x86_64 Linux (glibc 2.28 or newer), which install
without Rust, the source distribution and `SHA256SUMS`. Download the wheel for your
Python from the [releases page](https://github.com/itopall/Q-Core/releases), or with
the GitHub CLI:

```bash
gh release download v0.21.0 --repo itopall/Q-Core --pattern 'qcore_sim-0.21.0-cp312-*' --pattern SHA256SUMS
sha256sum --check --ignore-missing SHA256SUMS
pip install qcore_sim-0.21.0-cp312-cp312-manylinux_2_28_x86_64.whl
```

Replace `cp312` with your Python's tag, which
`python -c "import sys; print('cp%d%d' % sys.version_info[:2])"` prints. On other platforms, install the source distribution
`qcore_sim-0.21.0.tar.gz` the same way; pip then builds it, which needs a Rust
toolchain.

Check the install:

```bash
python -c "import qcore; c = qcore.Circuit(1, 1); c.h(0); c.measure_all(); print(qcore.run(c, 100, seed=1))"
```

## Python: from source

With a Rust toolchain and a clone of the repository, build into a virtual
environment with [maturin](https://www.maturin.rs/):

```bash
python3 -m venv .venv-fixtures
.venv-fixtures/bin/python -m pip install -r tools/requirements-fixtures.txt
cd bindings/python
VIRTUAL_ENV=$PWD/../../.venv-fixtures ../../.venv-fixtures/bin/maturin develop --release --locked
```

`tools/requirements-fixtures.txt` also installs Qiskit and Qiskit Aer, which the
test suite and the [Qiskit example](qasm.md#from-qiskit-to-q-core) use; Q-Core itself
needs only NumPy.

## Rust

The crates are not on crates.io; depend on them by path or git:

```toml
[dependencies]
qcore-ir = { git = "https://github.com/itopall/Q-Core", tag = "v0.21.0" }
qcore-sim = { git = "https://github.com/itopall/Q-Core", tag = "v0.21.0" }
qcore-rt = { git = "https://github.com/itopall/Q-Core", tag = "v0.21.0" }
qcore-qasm = { git = "https://github.com/itopall/Q-Core", tag = "v0.21.0" }  # OpenQASM 3
```

See [Rust](rust.md) for what each crate holds.
