# Rust

The Python module wraps five crates; Rust programs use them directly.

| Crate | Holds |
|---|---|
| `qcore-ir` | `Circuit` and its ops, `Angle` (numbers and parameters), `Observable` |
| `qcore-sim` | the backends (`StateVectorBackend`, `StabilizerBackend`, `MpsBackend`, `DensityMatrixBackend`), `NoiseModel`, `SeededRng` |
| `qcore-rt` | `run`, `run_with_noise`, `run_on(backend, …)`, `run_mps`, `run_auto`, `expectation`, `estimate`, `estimate_with_options`, `Session` |
| `qcore-algo` | reference algorithms: Bell, GHZ, Deutsch–Jozsa, Bernstein–Vazirani, QFT, Grover, QAOA MaxCut |
| `qcore-qasm` | `parse` and `to_qasm3` |

Every builder method returns a `Result`: invalid operations are errors, never panics.
The conventions (qubit order, bitstrings, seeds) are the ones described for
[Python](circuits.md).

## Run a circuit

<!-- example: crates/qcore-rt/examples/bell.rs -->
```rust
//! Build a Bell circuit, sample it, and compute an exact expectation value.
//!
//! `cargo run -p qcore-rt --example bell`

use qcore_ir::{Circuit, Observable};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bell = Circuit::new(2, 2);
    bell.h(0)?.cx(0, 1)?.measure_all()?;

    let counts = qcore_rt::run(&bell, 1000, 1)?;
    for (bits, k) in counts.iter() {
        println!("{bits}: {k}"); // highest clbit first, as in Python
    }
    assert_eq!(counts.get("00") + counts.get("11"), 1000);
    assert_eq!(counts, qcore_rt::run(&bell, 1000, 1)?); // same seed, same counts

    let mut pair = Circuit::new(2, 0);
    pair.h(0)?.cx(0, 1)?;
    let zz = qcore_rt::expectation(&pair, &Observable::from_labels(&[("ZZ", 1.0)])?)?;
    println!("<ZZ> = {zz}");
    assert!((zz - 1.0).abs() < 1e-12);
    Ok(())
}
```

## Backends and noise

<!-- example: crates/qcore-rt/examples/backends_and_noise.rs -->
```rust
//! Choose a backend explicitly or automatically, and add a noise model.
//!
//! `cargo run -p qcore-rt --example backends_and_noise`

use qcore_ir::Circuit;
use qcore_rt::Method;
use qcore_sim::{
    MpsBackend, MpsOptions, NoiseModel, PauliChannel, ReadoutError, StabilizerBackend,
};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A 500-qubit GHZ state on the stabilizer backend.
    let n = 500;
    let mut ghz = Circuit::new(n, n);
    ghz.h(0)?;
    for q in 1..n {
        ghz.cx(q - 1, q)?;
    }
    ghz.measure_all()?;
    let counts = qcore_rt::run_on(&StabilizerBackend::default(), &ghz, 10, 1)?;
    assert_eq!(counts.len(), 2); // all 0s or all 1s

    // A chain on the matrix-product-state backend, with a bond-dimension cap.
    let mut chain = Circuit::new(100, 100);
    for _ in 0..3 {
        for q in 0..100 {
            chain.ry(0.3, q)?;
        }
        for q in 0..99 {
            chain.rzz(0.5, q, q + 1)?;
        }
    }
    chain.measure_all()?;
    let options = MpsOptions {
        max_bond: Some(4),
        ..MpsOptions::default()
    };
    let mps = MpsBackend::default().with_options(options);
    let (_, report) = qcore_rt::run_mps(&mps, &chain, 100, 1)?;
    println!(
        "max bond {}, fidelity lower bound {:.6}",
        report.max_bond, report.fidelity_lower_bound
    );
    assert_eq!(report.max_bond, 4);

    // The automatic choice says which backend reproduces its counts.
    let auto = qcore_rt::run_auto(&ghz, 10, 1, None)?;
    assert_eq!(auto.method, Method::Stabilizer);
    assert_eq!(auto.counts, counts);

    // Depolarizing gate errors and readout errors.
    let noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.01)?)?
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.03)?)?
        .with_readout_error(ReadoutError::new(0.02, 0.05)?);
    let mut bell = Circuit::new(2, 2);
    bell.h(0)?.cx(0, 1)?.measure_all()?;
    let noisy = qcore_rt::run_with_noise(&bell, 10_000, 1, &noise)?;
    println!(
        "noisy Bell: 01 {} times, 10 {} times",
        noisy.get("01"),
        noisy.get("10")
    );
    assert!(noisy.get("01") + noisy.get("10") > 0);
    Ok(())
}
```

## Sessions

<!-- example: crates/qcore-rt/examples/session.rs -->
```rust
//! An interactive session: apply, peek without collapsing, then measure.
//!
//! `cargo run -p qcore-rt --example session`

use qcore_ir::Circuit;
use qcore_rt::Session;

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = Session::new(2, 7)?;
    let mut bell = Circuit::new(2, 0);
    bell.h(0)?.cx(0, 1)?;
    session.apply(&bell)?;

    let p = session.probabilities()?; // a peek: nothing collapses
    println!("probabilities: {p:?}");
    assert!((p[0] - 0.5).abs() < 1e-12 && (p[3] - 0.5).abs() < 1e-12);

    let a = session.measure(0)?; // collapses
    let b = session.measure(1)?;
    println!("measured {} and {}", u8::from(a), u8::from(b));
    assert_eq!(a, b); // the partner always agrees
    Ok(())
}
```

## Gradients and a small VQE

`qcore_rt::gradient` gives the exact energy and its gradient by adjoint
differentiation; `qcore_rt::parameter_shift` estimates the gradient from shots.

<!-- example: crates/qcore-rt/examples/vqe.rs -->
```rust
//! A small VQE: minimize the energy of a 2-qubit transverse-field Ising model with a
//! real-amplitude ansatz and plain gradient descent on exact (adjoint) gradients.
//!
//! `cargo run -p qcore-rt --example vqe`

use qcore_ir::{Angle, Circuit, Observable};

/// Runs `steps` gradient-descent steps from the fixed start and returns the energy.
pub fn minimize(steps: usize) -> Result<f64, Box<dyn std::error::Error>> {
    // H = ZZ + 0.5 (XI + IX); its ground energy is −√2.
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])?;

    // Ry layer, CX, Ry layer: real amplitudes, 4 parameters.
    let mut ansatz = Circuit::new(2, 0);
    ansatz
        .ry(Angle::param(0), 0)?
        .ry(Angle::param(1), 1)?
        .cx(0, 1)?
        .ry(Angle::param(2), 0)?
        .ry(Angle::param(3), 1)?;

    let mut values = vec![0.5, -0.5, 0.5, -0.5];
    let learning_rate = 0.2;
    for _ in 0..steps {
        let g = qcore_rt::gradient(&ansatz, &h, &values)?;
        for (v, d) in values.iter_mut().zip(&g.gradient) {
            *v -= learning_rate * d;
        }
    }
    Ok(qcore_rt::gradient(&ansatz, &h, &values)?.value)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let energy = minimize(300)?;
    let exact = -std::f64::consts::SQRT_2;
    println!("energy after 300 steps: {energy:.9}");
    println!("exact ground energy: {exact:.9}");
    assert!((energy - exact).abs() < 1e-6);
    Ok(())
}
```

## OpenQASM 3

<!-- example: crates/qcore-qasm/examples/qasm.rs -->
```rust
//! Parse OpenQASM 3, run it, and export it back.
//!
//! `cargo run -p qcore-qasm --example qasm`

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = r#"
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c = measure q;
    "#;
    let circuit = qcore_qasm::parse(source)?;
    let counts = qcore_rt::run(&circuit, 100, 1)?;
    assert_eq!(counts.get("00") + counts.get("11"), 100);

    let text = qcore_qasm::to_qasm3(&circuit)?;
    println!("{text}");
    assert_eq!(qcore_qasm::parse(&text)?, circuit); // the round trip is exact
    Ok(())
}
```

The API reference is in the source's doc comments: `cargo doc --workspace --open`.

Next: [limitations](limitations.md).
