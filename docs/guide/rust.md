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
the Hessian, which `qcore_rt::hessian(..).map(Evaluation::from)` hands over. Every extension is an optional field, off by default: `bounds:
Some(Bounds::new(&[(Some(-1.0), Some(1.0)), (None, Some(2.0))])?)` keeps gradient
descent, Adam, SPSA and Nelder–Mead in a box, `line_search: LineSearch::StrongWolfe`
gives L-BFGS a strong-Wolfe search, and `Spsa`'s `resamplings` and
`calibration: Some(SpsaCalibration { .. })` average perturbations and set the gain
from the cost at the start; the rules are those of
[the Python API](expectation.md#optimizers). The example runs L-BFGS on exact
gradients, Newton on the exact Hessian, and SPSA on shot-based estimates, plain and
calibrated.

<!-- example: crates/qcore-rt/examples/vqe.rs -->
```rust
//! A small VQE: minimize the energy of a 2-qubit transverse-field Ising model with a
//! real-amplitude ansatz, first with L-BFGS on exact (adjoint) gradients, then with
//! damped Newton on the exact Hessian, then with SPSA on shot-based energy estimates,
//! plain and with gain calibration and resampling.
//!
//! `cargo run -p qcore-rt --example vqe`

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, Lbfgs, Newton, Optimizer, Spsa, SpsaCalibration};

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

/// What the shot-based run found.
pub struct ShotRun {
    /// The last energy estimate.
    pub estimate: f64,
    /// Its standard error.
    pub std_error: f64,
    /// The exact energy at the parameters SPSA returned.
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
    run_spsa(&spsa, shots)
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
    run_spsa(&spsa, shots)
}

fn run_spsa(spsa: &Spsa, shots: usize) -> Result<ShotRun, Box<dyn std::error::Error>> {
    let (ansatz, h) = problem()?;
    let mut calls = 0u64;
    let mut std_error = f64::NAN;
    let mut cost = |x: &[f64]| {
        calls += 1;
        let e = qcore_rt::estimate(&ansatz.bind(x)?, &h, shots, 1000 + calls)?;
        std_error = e.std_error;
        Ok::<_, Box<dyn std::error::Error>>(Evaluation::value_only(e.value))
    };
    let result = spsa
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
