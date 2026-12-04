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
