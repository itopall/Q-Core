//! A small VQE: minimize the energy of a 2-qubit transverse-field Ising model with a
//! real-amplitude ansatz, first with L-BFGS on exact (adjoint) gradients, then with
//! damped Newton, Newton-CG and trust-region Newton-CG on the exact Hessian, L-BFGS-B
//! with box bounds, COBYLA with an entanglement constraint and box bounds, CMA-ES with box
//! bounds, then on shot-based energy estimates with SPSA, plain and with gain calibration
//! and resampling, and with CMA-ES.
//!
//! `cargo run -p qcore-rt --example vqe`

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Bounds, CmaEs, Cobyla, Constraints, Evaluation, Lbfgs, LbfgsB, Newton, NewtonCg,
    OptimizeResult, Optimizer, Spsa, SpsaCalibration, TrustNcg,
};

type Problem = (Circuit, Observable);

/// The ansatz and the Hamiltonian `H = ZZ + 0.5 (XI + IX)`, whose ground energy is −√2.
fn problem() -> Result<Problem, Box<dyn std::error::Error>> {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])?;

    // Ry layer, CX, Ry layer: real amplitudes, 4 parameters.
    let mut ansatz = Circuit::new(2, 0);
    ansatz
        .ry(Angle::param(0), 0)?
        .ry(Angle::param(1), 1)?
        .cx(0, 1)?
        .ry(Angle::param(2), 0)?
        .ry(Angle::param(3), 1)?;
    Ok((ansatz, h))
}

const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];

/// L-BFGS on exact gradients: the energy it reaches and the iterations it took.
pub fn minimize_exact() -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut cost = |x: &[f64]| {
        let g = qcore_rt::gradient(&ansatz, &h, x)?;
        Ok::<_, qcore_sim::SimError>(Evaluation::with_gradient(g.value, g.gradient))
    };
    let result = Lbfgs::default().minimize(&mut cost, &START)?;
    Ok((result.value, result.iterations))
}

/// Damped Newton on the exact Hessian: the energy it reaches and the iterations it took.
pub fn minimize_newton() -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut cost = |x: &[f64]| qcore_rt::hessian(&ansatz, &h, x).map(Evaluation::from);
    let result = Newton::default().minimize(&mut cost, &START)?;
    Ok((result.value, result.iterations))
}

/// Line-search Newton-CG (SciPy's `Newton-CG`) on the exact Hessian: the energy it
/// reaches and the iterations it took.
pub fn minimize_newton_cg() -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut cost = |x: &[f64]| qcore_rt::hessian(&ansatz, &h, x).map(Evaluation::from);
    let result = NewtonCg::default().minimize(&mut cost, &START)?;
    Ok((result.value, result.iterations))
}

/// Trust-region Newton-CG (SciPy's `trust-ncg`) on the exact Hessian: the energy it
/// reaches and the iterations it took.
pub fn minimize_trust_ncg() -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut cost = |x: &[f64]| qcore_rt::hessian(&ansatz, &h, x).map(Evaluation::from);
    let result = TrustNcg::default().minimize(&mut cost, &START)?;
    Ok((result.value, result.iterations))
}

/// L-BFGS-B (SciPy's `L-BFGS-B`) on exact gradients with every angle kept in `[−π, π]`:
/// the energy it reaches and the iterations it took.
pub fn minimize_bounded() -> Result<(f64, usize), Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let pi = std::f64::consts::PI;
    let lbfgsb = LbfgsB {
        bounds: Some(Bounds::new(&[(Some(-pi), Some(pi)); 4])?),
        ..LbfgsB::default()
    };
    let mut cost = |x: &[f64]| {
        let g = qcore_rt::gradient(&ansatz, &h, x)?;
        Ok::<_, qcore_sim::SimError>(Evaluation::with_gradient(g.value, g.gradient))
    };
    let result = lbfgsb.minimize(&mut cost, &START)?;
    Ok((result.value, result.iterations))
}

/// COBYLA with box bounds `[−π, π]` and an entanglement constraint: the ansatz's
/// concurrence `|sin θ_0 · cos θ_1|` is kept at most `1/2` (`1/4 − C² ≥ 0`), which
/// raises the minimum energy to `−1.375`. The constraint and the bounds hold at the end;
/// during the run COBYLA may evaluate the cost outside them.
pub fn minimize_constrained() -> Result<OptimizeResult, Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let pi = std::f64::consts::PI;
    let cobyla = Cobyla {
        initial_radius: 0.5,
        constraints: Some(Constraints::new().at_least_zero(|x| {
            let concurrence = x[0].sin() * x[1].cos();
            vec![0.25 - concurrence * concurrence]
        })),
        bounds: Some(Bounds::new(&[(Some(-pi), Some(pi)); 4])?),
        ..Cobyla::default()
    };
    let mut cost = |x: &[f64]| {
        let value = qcore_rt::expectation(&ansatz.bind(x)?, &h)?;
        Ok::<_, Box<dyn std::error::Error>>(Evaluation::value_only(value))
    };
    Ok(cobyla
        .minimize(&mut cost, &START)
        .map_err(|e| e.to_string())?)
}

/// CMA-ES on exact energies, values only, with every angle kept in `[−π, π]`.
pub fn minimize_cma_es() -> Result<OptimizeResult, Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let pi = std::f64::consts::PI;
    let cma_es = CmaEs {
        initial_step: 0.5,
        bounds: Some(Bounds::new(&[(Some(-pi), Some(pi)); 4])?),
        ..CmaEs::default()
    };
    let mut cost = |x: &[f64]| {
        let value = qcore_rt::expectation(&ansatz.bind(x)?, &h)?;
        Ok::<_, Box<dyn std::error::Error>>(Evaluation::value_only(value))
    };
    Ok(cma_es
        .minimize(&mut cost, &START)
        .map_err(|e| e.to_string())?)
}

/// What the shot-based run found.
pub struct ShotRun {
    /// The last energy estimate.
    pub estimate: f64,
    /// Its standard error.
    pub std_error: f64,
    /// The exact energy at the parameters the optimizer returned.
    pub exact: f64,
}

/// SPSA on estimates of `shots` shots per energy; evaluation `i` uses seed `1000 + i`.
pub fn minimize_shots(shots: usize) -> Result<ShotRun, Box<dyn std::error::Error>> {
    let spsa = Spsa {
        a: 0.6,
        max_iterations: 300,
        seed: 5,
        ..Spsa::default()
    };
    run_shots(&spsa, shots)
}

/// SPSA with its gain `a` calibrated from 10 perturbations at the start, so that the
/// first step moves each parameter by about 0.3 (no `a` tuned by hand), and two
/// perturbations averaged per step: half the iterations for about the same evaluations.
pub fn minimize_shots_calibrated(shots: usize) -> Result<ShotRun, Box<dyn std::error::Error>> {
    let spsa = Spsa {
        max_iterations: 150,
        seed: 5,
        resamplings: 2,
        calibration: Some(SpsaCalibration {
            steps: 10,
            target_magnitude: 0.3,
            seed: 3,
        }),
        ..Spsa::default()
    };
    run_shots(&spsa, shots)
}

/// CMA-ES on the same estimates. Its tolerances cannot tell when noise hides all progress,
/// so `max_evaluations` ends the run (about what SPSA spends); a population over the
/// default of 8 averages more of the noise. `return_mean` ends with one evaluation at the mean of
/// the distribution, so the estimate is not the luckiest of many noisy ones.
pub fn minimize_shots_cma_es(shots: usize) -> Result<ShotRun, Box<dyn std::error::Error>> {
    let cma_es = CmaEs {
        population: Some(24),
        max_evaluations: Some(600),
        seed: 5,
        return_mean: true,
        ..CmaEs::default()
    };
    run_shots(&cma_es, shots)
}

fn run_shots(
    optimizer: &impl Optimizer,
    shots: usize,
) -> Result<ShotRun, Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut calls = 0u64;
    let mut std_error = f64::NAN;
    let mut cost = |x: &[f64]| {
        calls += 1;
        let e = qcore_rt::estimate(&ansatz.bind(x)?, &h, shots, 1000 + calls)?;
        std_error = e.std_error;
        Ok::<_, Box<dyn std::error::Error>>(Evaluation::value_only(e.value))
    };
    let result = optimizer
        .minimize(&mut cost, &START)
        .map_err(|e| e.to_string())?;
    let exact = qcore_rt::gradient(&ansatz, &h, &result.x)?.value;
    Ok(ShotRun {
        estimate: result.value,
        std_error,
        exact,
    })
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exact = -std::f64::consts::SQRT_2;
    let (energy, iterations) = minimize_exact()?;
    println!("L-BFGS energy after {iterations} iterations: {energy:.9}");
    println!("exact ground energy: {exact:.9}");
    assert!((energy - exact).abs() < 1e-6);

    let (energy, iterations) = minimize_newton()?;
    println!("Newton energy after {iterations} iterations: {energy:.9}");
    assert!((energy - exact).abs() < 1e-6);

    let (energy, iterations) = minimize_newton_cg()?;
    println!("Newton-CG energy after {iterations} iterations: {energy:.9}");
    assert!((energy - exact).abs() < 1e-6);

    let (energy, iterations) = minimize_trust_ncg()?;
    println!("trust-region Newton-CG energy after {iterations} iterations: {energy:.9}");
    assert!((energy - exact).abs() < 1e-6);

    let (energy, iterations) = minimize_bounded()?;
    println!("L-BFGS-B energy in [-π, π] after {iterations} iterations: {energy:.9}");
    assert!((energy - exact).abs() < 1e-6);

    let constrained = minimize_constrained()?;
    println!(
        "COBYLA energy with concurrence at most 1/2: {:.6}",
        constrained.value
    );
    assert!((constrained.value + 1.375).abs() < 1e-6);
    assert!(constrained.converged);

    let cma_es = minimize_cma_es()?;
    println!(
        "CMA-ES energy in [-π, π] after {} evaluations: {:.9}",
        cma_es.evaluations, cma_es.value
    );
    assert!((cma_es.value - exact).abs() < 1e-6);
    assert!(cma_es.converged);

    let run = minimize_shots(4000)?;
    println!(
        "SPSA energy estimate (4000 shots): {:.4} ± {:.4}; exact at its parameters: {:.4}",
        run.estimate, run.std_error, run.exact
    );
    assert!((run.estimate - run.exact).abs() <= 5.0 * run.std_error);

    let run = minimize_shots_calibrated(4000)?;
    println!(
        "calibrated SPSA, 2 resamplings: {:.4} ± {:.4}; exact at its parameters: {:.4}",
        run.estimate, run.std_error, run.exact
    );
    assert!((run.estimate - run.exact).abs() <= 5.0 * run.std_error);

    let run = minimize_shots_cma_es(4000)?;
    println!(
        "CMA-ES energy estimate (4000 shots): {:.4} ± {:.4}; exact at its parameters: {:.4}",
        run.estimate, run.std_error, run.exact
    );
    assert!((run.estimate - run.exact).abs() <= 5.0 * run.std_error);
    Ok(())
}
