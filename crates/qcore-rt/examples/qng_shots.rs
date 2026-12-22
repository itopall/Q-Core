//! Quantum natural gradient from shots on the VQE problem of `vqe.rs`: [`Qng`] over
//! [`qcore_rt::shot_cost`] with the full metric (fidelity parameter-shift) and with its
//! block-diagonal approximation (one circuit per layer), plus a standalone shot estimate
//! of the block-diagonal metric via [`qcore_rt::metric_tensor_shots`].
//!
//! `cargo run -p qcore-rt --example qng_shots`

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Optimizer, Qng};
use qcore_rt::{EstimateOptions, MetricApprox};
use qcore_sim::StateVectorBackend;

const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];
const SHOTS: usize = 1000;

/// The real-amplitude ansatz and `H = ZZ + 0.5 (XI + IX)`, ground energy −√2.
fn problem() -> Result<(Circuit, Observable), Box<dyn std::error::Error>> {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])?;
    let mut ansatz = Circuit::new(2, 0);
    ansatz
        .ry(Angle::param(0), 0)?
        .ry(Angle::param(1), 1)?
        .cx(0, 1)?
        .ry(Angle::param(2), 0)?
        .ry(Angle::param(3), 1)?;
    Ok((ansatz, h))
}

/// The exact energy at `x` above the ground energy.
fn gap(ansatz: &Circuit, h: &Observable, x: &[f64]) -> Result<f64, Box<dyn std::error::Error>> {
    Ok(qcore_rt::expectation(&ansatz.bind(x)?, h)? + std::f64::consts::SQRT_2)
}

/// Runs `Qng` over `shot_cost` with `metric`: the exact energy gap at the final point
/// and the shots the cost reported running.
pub fn run_qng(metric: MetricApprox) -> Result<(f64, u64), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let backend = StateVectorBackend::default();
    let mut cost = qcore_rt::shot_cost(&backend, &ansatz, &h, SHOTS, EstimateOptions::default(), 7);
    let qng = Qng {
        metric,
        absolute_metric: true,
        regularization: 1e-2,
        learning_rate: 0.1,
        max_iterations: 60,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let result = qng.minimize_requested(&mut cost, &START)?;
    Ok((gap(&ansatz, &h, &result.x)?, result.shots.unwrap_or(0)))
}

/// Maximum absolute entrywise difference between the shot-estimated block-diagonal
/// metric and its exact counterpart at `START`.
pub fn block_metric_error() -> Result<f64, Box<dyn std::error::Error>> {
    let (ansatz, _) = problem()?;
    let backend = StateVectorBackend::default();
    let exact = qcore_rt::metric_tensor_approx(&ansatz, &START, MetricApprox::BlockDiagonal)?;
    let sampled = qcore_rt::metric_tensor_shots(
        &backend,
        &ansatz,
        &START,
        MetricApprox::BlockDiagonal,
        SHOTS,
        7,
    )?;
    let max_diff = exact
        .iter()
        .zip(&sampled.metric)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    Ok(max_diff)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let max_diff = block_metric_error()?;
    println!("block metric ({SHOTS} shots): max |sampled - exact| = {max_diff:.4}");
    for (name, approx) in [
        ("QNG full: ", MetricApprox::Full),
        ("QNG block:", MetricApprox::BlockDiagonal),
    ] {
        let (energy_gap, shots) = run_qng(approx)?;
        println!("{name} E - E0 = {energy_gap:.4}, {shots} shots run");
    }
    Ok(())
}
