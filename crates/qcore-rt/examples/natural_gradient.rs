//! Plain and natural-gradient descent on the VQE problem of `vqe.rs`: the same step size,
//! but the natural gradient ([`Qng`]) preconditions each step with the metric tensor of
//! the ansatz, `(g + εI) x = ∇E`, and needs far fewer steps to reach the ground energy.
//!
//! `cargo run -p qcore-rt --example natural_gradient`

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, GradientDescent, Optimizer, Qng};

/// The step size of both descents.
pub const STEP: f64 = 0.1;
/// The regularisation `ε` of the natural gradient.
pub const REGULARIZATION: f64 = 1e-3;
/// A run stops once `E − E₀` falls below this.
pub const TOLERANCE: f64 = 1e-6;
const MAX_STEPS: usize = 2000;
const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];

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

/// Steps of descent until `E − E₀ < TOLERANCE`, and the energy reached; plain gradient
/// descent ([`GradientDescent`]), or natural-gradient descent ([`Qng`]) when `natural`
/// is set. Both take the fixed step `STEP`; the count is read from the run's history.
pub fn descend(natural: bool) -> Result<(usize, f64), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let ground = -std::f64::consts::SQRT_2;
    let result = if natural {
        let qng = Qng {
            learning_rate: STEP,
            regularization: REGULARIZATION,
            max_iterations: MAX_STEPS,
            ..Qng::default()
        };
        qng.minimize(
            &mut |x: &[f64]| qcore_rt::metric_evaluation(&ansatz, &h, x),
            &START,
        )?
    } else {
        let descent = GradientDescent {
            learning_rate: STEP,
            max_iterations: MAX_STEPS,
            ..GradientDescent::default()
        };
        descent.minimize(
            &mut |x: &[f64]| {
                let g = qcore_rt::gradient(&ansatz, &h, x)?;
                Ok::<_, qcore_sim::SimError>(Evaluation::with_gradient(g.value, g.gradient))
            },
            &START,
        )?
    };
    result
        .history
        .iter()
        .find(|step| step.value - ground < TOLERANCE)
        .map(|step| (step.iteration, step.value))
        .ok_or_else(|| format!("no convergence in {MAX_STEPS} steps").into())
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (plain, e_plain) = descend(false)?;
    let (natural, e_natural) = descend(true)?;
    println!("ground energy  -√2 = {:.6}", -std::f64::consts::SQRT_2);
    println!("plain gradient   {plain:4} steps, E = {e_plain:.6}");
    println!("natural gradient {natural:4} steps, E = {e_natural:.6}");
    Ok(())
}
