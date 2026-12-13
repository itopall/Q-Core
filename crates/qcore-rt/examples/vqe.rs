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
