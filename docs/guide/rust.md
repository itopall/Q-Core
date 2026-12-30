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
[Python](circuits.md). For games, `qcore-director` builds keyed enemy intents, packs,
world generation, loot and replay logs on top of `Session`; see
[Quantum director](director.md).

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

`Session::share_classical` (or `share_classical_of`, from a template circuit) gives a
session a register and variables kept across `apply` calls, with `circuit`,
`register`, `set_register`, `value` and `set_value` between calls; the rules are
those of [the Python API](sessions.md#keeping-a-score-classical-state-across-calls).

## Gradients and a small VQE

`qcore_rt::gradient` gives the exact energy and its gradient by adjoint
differentiation; `qcore_rt::parameter_shift` estimates the gradient from shots.
`qcore_rt::optimize` minimizes a cost function: `GradientDescent` (with momentum),
`Adam`, `Lbfgs` and `Spsa` all implement `Optimizer`, whose `minimize` takes a closure
returning an `Evaluation` (a value and, when the optimizer needs it, a gradient) and
returns an `OptimizeResult` with the history; `NelderMead` (SciPy's downhill simplex)
needs only values, and `Newton` (damped Newton with an Armijo line search) also needs
the Hessian, which `qcore_rt::hessian(..).map(Evaluation::from)` hands over, as do
`NewtonCg` and `TrustNcg` (SciPy's `Newton-CG` and `trust-ncg`, which read it only in
Hessian–vector products); `LbfgsB` is SciPy's `L-BFGS-B`, limited-memory BFGS with
`bounds` (`docs/newton-cg-lbfgsb.md`); `Cobyla` is SciPy 1.15.3's `COBYLA`, values only
under `Constraints` (`at_least_zero`, `equal_zero`) and `bounds`, and unlike the others it
evaluates the cost outside the bounds (`docs/cobyla-constraints.md`); `CmaEs` is CMA-ES,
values only, for costs that are noisy or have no gradient (`docs/cma-es.md`): set its
`max_evaluations` for a shot-based cost. Every extension is
an optional field, off by default: `bounds:
Some(Bounds::new(&[(Some(-1.0), Some(1.0)), (None, Some(2.0))])?)` keeps gradient
descent, Adam, SPSA, Nelder–Mead and CMA-ES in a box, `line_search: LineSearch::StrongWolfe`
gives L-BFGS a strong-Wolfe search, and `Spsa`'s `resamplings` and
`calibration: Some(SpsaCalibration { .. })` average perturbations and set the gain
from the cost at the start; the rules are those of
[the Python API](expectation.md#optimizers). The example runs L-BFGS on exact
gradients, Newton, Newton-CG and trust-region Newton-CG on the exact Hessian, L-BFGS-B
with every angle in `[−π, π]`, COBYLA with the ansatz's entanglement bounded as well,
CMA-ES on exact energies, and on shot-based estimates SPSA, plain and calibrated, and
CMA-ES.

<!-- example: crates/qcore-rt/examples/vqe.rs -->
```rust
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
```

`qcore_rt::hessian`, `qcore_rt::parameter_shift_hessian`, `qcore_rt::metric_tensor`
and `qcore_rt::natural_gradient` add second-order information
(`docs/variational-extensions.md`). `qcore_rt::optimize::Qng` descends along the natural
gradient, with `qcore_rt::metric_evaluation` as its cost (`docs/natural-gradient-newton.md`).
The example runs `GradientDescent` and `Qng` with the same step size and counts the
steps each needs.

<!-- example: crates/qcore-rt/examples/natural_gradient.rs -->
```rust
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
```

`Optimizer::minimize_requested` hands the cost a `Request` per call, so a cost computes
only what the optimizer needs, and `Evaluation` can report the shots a call ran and its
standard errors (`docs/shot-aware-optimization.md`). `qcore_rt::shot_cost` and
`qcore_rt::exact_cost` build such costs. `qcore_rt::optimize::Icans` chooses each
parameter's gradient shots per iteration and stops on a shot budget; over
`Allocation::Sampled` it is Rosalin. `qcore_rt::optimize::QnSpsa` preconditions SPSA's
step with a metric estimated from `qcore_rt::fidelity`. The example runs all three on the
VQE problem above.

<!-- example: crates/qcore-rt/examples/shot_aware.rs -->
```rust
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
```

### Shot-based and block-diagonal metrics

`qcore_rt::metric_tensor_approx` computes the exact full, block-diagonal
(`MetricApprox::BlockDiagonal`, one layer of commuting generators per block) or
diagonal (`MetricApprox::Diagonal`) metric; `qcore_rt::metric_tensor_shots` estimates
any of the three from shots on a backend. `qcore_rt::shot_cost` answers metric
requests using `metric_tensor_shots`, so `Qng` can run from shots via
`minimize_requested` with `metric`, `value_shots`, `gradient_shots`, `metric_shots`
and `shot_budget`. Because a sampled full metric (from fidelity shifts) can be
indefinite, setting `absolute_metric: true` replaces `g` with `|g|` from its
eigendecomposition so the linear solve still succeeds. The design is in
`docs/shot-based-metrics.md`.

<!-- example: crates/qcore-rt/examples/qng_shots.rs -->
```rust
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
```

<!-- output: crates/qcore-rt/examples/qng_shots.rs -->
```text
block metric (1000 shots): max |sampled - exact| = 0.0158
QNG full:  E - E0 = 0.0007, 2806000 shots run
QNG block: E - E0 = 0.0019, 1220000 shots run
```

## Trotter circuits and phase estimation

`qcore_algo::trotter(&observable, time, steps, order)` builds the Trotter circuit for
`e^{-iHt}`, with `TrotterOrder::First` (Lie–Trotter), `Second` or `Suzuki(k)` for an even
`k` from 4 to `MAX_SUZUKI_ORDER` (12); other orders return
`AlgoError::InvalidTrotterOrder`. `append_trotter` adds it to a circuit on chosen qubits,
optionally controlled by one qubit (identity terms then become a `Phase` on the control,
so the controlled evolution keeps its global phase). `phase_estimation`,
`phase_estimation_powers` and `iterative_phase_estimation` build the phase-estimation
circuits and `phase_from_bits` decodes an outcome; they behave as in the Python guide
([Algorithms](algorithms.md#trotter-circuits-and-phase-estimation)), with the evaluation
qubits first and the target register after them (after the ancilla for the iterative
form). The example compares the orders and reads the phase `5/8` of a diagonal
evolution with each form.

<!-- example: crates/qcore-rt/examples/trotter_phase.rs -->
```rust
//! Trotter circuits for `e^{-iHt}` and phase estimation of an evolution built from them:
//! the error of each product-formula order, then the same eigenphase read by canonical
//! and by iterative phase estimation.
//!
//! `cargo run -p qcore-rt --example trotter_phase`

use qcore_algo::{
    iterative_phase_estimation, phase_estimation, phase_estimation_powers, phase_from_bits,
    trotter, TrotterOrder,
};
use qcore_ir::{Circuit, Observable};
use std::f64::consts::TAU;

/// The most frequent outcome of `circuit` after measuring evaluation qubits `0..bits`
/// (`measure` is false for a circuit that measures itself), and the phase it stands for.
fn read_phase(
    mut circuit: Circuit,
    bits: usize,
    measure: bool,
) -> Result<(String, usize, f64), Box<dyn std::error::Error>> {
    if measure {
        for j in 0..bits {
            circuit.measure(j, j)?;
        }
    }
    let counts = qcore_rt::run(&circuit, 200, 1)?;
    let (key, hits) = counts
        .iter()
        .max_by_key(|&(_, hits)| hits)
        .map(|(key, hits)| (key.to_string(), hits))
        .ok_or("no counts")?;
    let phase = phase_from_bits(u64::from_str_radix(&key, 2)?, bits)?;
    Ok((key, hits, phase))
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    // H = ZZ + 0.5 (XI + IX): the terms do not commute, so a product formula has an
    // error. The reference is the order-4 formula with 256 steps, converged far below
    // the errors shown. The observable is <XI> after evolving |00> for time 1.
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])?;
    let probe = Observable::from_labels(&[("XI", 1.0)])?;
    let measured = |steps: usize, order: TrotterOrder| -> Result<f64, Box<dyn std::error::Error>> {
        Ok(qcore_rt::expectation(
            &trotter(&h, 1.0, steps, order)?,
            &probe,
        )?)
    };
    let reference = measured(256, TrotterOrder::Suzuki(4))?;
    for (name, order) in [
        ("Lie-Trotter", TrotterOrder::First),
        ("second order", TrotterOrder::Second),
        ("Suzuki 4", TrotterOrder::Suzuki(4)),
    ] {
        let error = (measured(4, order)? - reference).abs();
        println!("{name:12}, 4 steps: error {error:.2e}");
    }
    // Suzuki orders are even, from 4 to 12; anything else is an error, not a panic.
    assert!(trotter(&h, 1.0, 4, TrotterOrder::Suzuki(3)).is_err());

    // U = e^{-iHt} for H = 0.25 Z + 0.125 Z, whose terms commute (a product formula is
    // exact). The target starts in |00> where H = 0.375; with t = 2 pi the phase is
    // 1 - 3/8 = 5/8, exact in 3 evaluation bits.
    let m = 3;
    let diagonal = Observable::from_labels(&[("ZI", 0.125), ("IZ", 0.25)])?;
    let unitary = trotter(&diagonal, TAU, 1, TrotterOrder::Second)?;
    let (key, hits, phase) = read_phase(phase_estimation(m, &unitary)?, m, true)?;
    println!("phase_estimation:        {key} x{hits} -> {phase}");
    assert_eq!(key, "101");
    assert!((phase - 0.625).abs() < 1e-12);

    // With the powers U^(2^j) given, each is applied once; the iterative form reads the
    // same bits through one ancilla and measures itself.
    let powers = (0..m)
        .map(|j| trotter(&diagonal, TAU * (1u64 << j) as f64, 1, TrotterOrder::Second))
        .collect::<Result<Vec<_>, _>>()?;
    let (key, hits, phase) = read_phase(phase_estimation_powers(m, &powers)?, m, true)?;
    println!("phase_estimation_powers: {key} x{hits} -> {phase}");
    assert!((phase - 0.625).abs() < 1e-12);
    let iterative = iterative_phase_estimation(m, &powers)?;
    println!(
        "the iterative circuit has {} qubits instead of {}",
        iterative.num_qubits(),
        m + 2
    );
    let (key, hits, phase) = read_phase(iterative, m, false)?;
    println!("iterative:               {key} x{hits} -> {phase}");
    assert!((phase - 0.625).abs() < 1e-12);
    Ok(())
}
```

<!-- output: crates/qcore-rt/examples/trotter_phase.rs -->
```text
Lie-Trotter , 4 steps: error 4.52e-2
second order, 4 steps: error 1.42e-3
Suzuki 4    , 4 steps: error 2.83e-6
phase_estimation:        101 x200 -> 0.625
phase_estimation_powers: 101 x200 -> 0.625
the iterative circuit has 3 qubits instead of 5
iterative:               101 x200 -> 0.625
```

## Shor's algorithm with one control qubit

`qcore_algo::order_finding` holds the whole evaluation register: `m + ⌈log₂ n⌉` qubits,
18 for `n = 35`. `iterative_order_finding(a, n, m)` reads the same `m` bits through one
control qubit that it measures and resets, so it needs `⌈log₂ n⌉ + 1` qubits, 7 for
`n = 35`. Its classical register has the probabilities of `order_finding`'s evaluation
register, value for value, and `order_from_bits` decodes both. The circuit measures as
it goes, so a backend runs it shot by shot. Python has no such function yet; there the
same circuit is `iterative_phase_estimation_from` with the multipliers of
[Algorithms](algorithms.md#order-finding-and-shors-algorithm).

<!-- example: crates/qcore-rt/examples/shor_one_control.rs -->
```rust
//! Shor's algorithm with one control qubit: order finding read bit by bit, then the
//! factors. The circuit for 143 has 9 qubits, where the version with a full evaluation
//! register needs 24.
//!
//! `cargo run -p qcore-rt --example shor_one_control`

use qcore_algo::{
    default_evaluation_qubits, factors_from_order, iterative_order_finding, order_finding,
    order_from_bits,
};
use qcore_ir::Circuit;
use qcore_sim::{Backend, SeededRng, StateVectorBackend};

/// The register values of `shots` runs, bit `j` from clbit `j`.
fn outcomes(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
    let mut values = Vec::new();
    let mut rng = SeededRng::new(seed);
    StateVectorBackend::default().run_shots(circuit, shots, &mut rng, &mut |bits| {
        let value = bits.iter().rev().fold(0, |acc, &b| acc << 1 | u64::from(b));
        values.push(value);
    })?;
    Ok(values)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (n, a) in [(35, 2), (143, 2)] {
        let m = default_evaluation_qubits(n);
        let circuit = iterative_order_finding(a, n, m)?;
        let full = order_finding(a, n, m)?.num_qubits();
        println!(
            "n = {n}, a = {a}: {} qubits instead of {full}",
            circuit.num_qubits()
        );
        for value in outcomes(&circuit, 3, 7)? {
            let order = order_from_bits(value, m, a, n)?;
            let factors = match order {
                Some(r) => factors_from_order(a, r, n)?,
                None => None,
            };
            println!("  measured {value:>5}: order {order:?}, factors {factors:?}");
        }
    }
    Ok(())
}
```

<!-- output: crates/qcore-rt/examples/shor_one_control.rs -->
```text
n = 35, a = 2: 7 qubits instead of 18
  measured     2: order Some(12), factors Some((5, 7))
  measured  3415: order Some(12), factors Some((5, 7))
  measured     1: order Some(12), factors Some((5, 7))
n = 143, a = 2: 9 qubits instead of 24
  measured  7919: order Some(60), factors Some((11, 13))
  measured 42596: order Some(60), factors Some((11, 13))
  measured 22937: order None, factors None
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
