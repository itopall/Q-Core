//! Shot-aware optimization on the VQE problem of `vqe.rs`: iCANS picks each parameter's
//! gradient shots per iteration ([`Icans`] over [`qcore_rt::shot_cost`]), Rosalin is the
//! same optimizer over term sampling (`Allocation::Sampled`), and QN-SPSA ([`QnSpsa`])
//! preconditions SPSA's step with a metric estimated from fidelities.
//!
//! `cargo run -p qcore-rt --example shot_aware`

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, Icans, Optimizer, QnSpsa};
use qcore_rt::{Allocation, EstimateOptions};
use qcore_sim::StateVectorBackend;

const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];
/// The shots iCANS and Rosalin may request in all.
pub const SHOT_BUDGET: u64 = 200_000;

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

/// iCANS over a shot-based cost with `allocation` (Rosalin with `Allocation::Sampled`),
/// stopped by `SHOT_BUDGET`: the exact energy gap at the result and the shots the cost
/// reported running. The budget counts requested shots per estimate; with equal
/// allocation each estimate runs them once per commuting group, so more are reported.
pub fn icans(allocation: Allocation) -> Result<(f64, u64), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let backend = StateVectorBackend::default();
    let options = EstimateOptions {
        allocation,
        ..EstimateOptions::default()
    };
    let mut cost = qcore_rt::shot_cost(&backend, &ansatz, &h, 100, options, 7);
    let icans = Icans {
        learning_rate: 0.5,
        // Σ|c_k| bounds the gradient's Lipschitz constant for Pauli rotations.
        lipschitz: Some(2.0),
        // Two shots per component (the default) give a noisy variance estimate, and
        // one large request can then end the run early on the budget.
        min_shots: 10,
        max_iterations: 10_000,
        shot_budget: Some(SHOT_BUDGET),
        ..Icans::default()
    };
    let result = icans.minimize_requested(&mut cost, &START)?;
    Ok((gap(&ansatz, &h, &result.x)?, result.shots.unwrap_or(0)))
}

/// QN-SPSA on the exact energy with the exact fidelity: the energy gap at the result.
pub fn qn_spsa() -> Result<f64, Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let optimizer = QnSpsa {
        a: 0.5,
        max_iterations: 300,
        seed: 5,
        ..QnSpsa::default()
    };
    let mut cost = |x: &[f64]| -> Result<Evaluation, qcore_sim::SimError> {
        Ok(Evaluation::value_only(qcore_rt::expectation(
            &ansatz
                .bind(x)
                .map_err(qcore_sim::SimError::InvalidParameters)?,
            &h,
        )?))
    };
    let mut fidelity = |x: &[f64], y: &[f64]| qcore_rt::fidelity(&ansatz, x, y);
    let result = optimizer.minimize_with_fidelity(&mut cost, &mut fidelity, &START)?;
    gap(&ansatz, &h, &result.x)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (icans_gap, icans_shots) = icans(Allocation::Equal)?;
    println!("iCANS:   E - E0 = {icans_gap:.4}, {icans_shots} shots run");
    let (rosalin_gap, rosalin_shots) = icans(Allocation::Sampled)?;
    println!("Rosalin: E - E0 = {rosalin_gap:.4}, {rosalin_shots} shots run");
    println!(
        "QN-SPSA: E - E0 = {:.6} (exact energy and fidelity)",
        qn_spsa()?
    );
    Ok(())
}
