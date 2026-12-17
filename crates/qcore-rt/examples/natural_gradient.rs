//! Plain and natural-gradient descent on the VQE problem of `vqe.rs`: the same step size,
//! but the natural gradient preconditions each step with the metric tensor of the
//! ansatz, `(g + εI) x = ∇E`, and needs far fewer steps to reach the ground energy.
//!
//! `cargo run -p qcore-rt --example natural_gradient`

use qcore_ir::{Angle, Circuit, Observable};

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
/// descent, or natural-gradient descent when `natural` is set.
pub fn descend(natural: bool) -> Result<(usize, f64), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let ground = -std::f64::consts::SQRT_2;
    let mut x = START.to_vec();
    for steps in 0..MAX_STEPS {
        let (value, direction) = if natural {
            let r = qcore_rt::natural_gradient(&ansatz, &h, &x, REGULARIZATION)?;
            (r.value, r.direction)
        } else {
            let g = qcore_rt::gradient(&ansatz, &h, &x)?;
            (g.value, g.gradient)
        };
        if value - ground < TOLERANCE {
            return Ok((steps, value));
        }
        for (xi, d) in x.iter_mut().zip(direction) {
            *xi -= STEP * d;
        }
    }
    Err(format!("no convergence in {MAX_STEPS} steps").into())
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (plain, e_plain) = descend(false)?;
    let (natural, e_natural) = descend(true)?;
    println!("ground energy  -√2 = {:.6}", -std::f64::consts::SQRT_2);
    println!("plain gradient   {plain:4} steps, E = {e_plain:.6}");
    println!("natural gradient {natural:4} steps, E = {e_natural:.6}");
    Ok(())
}
