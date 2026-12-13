//! Optimizers (`docs/optimizers.md`): closed-form first steps, convex quadratics,
//! Rosenbrock, SPSA, the VQE of `examples/vqe.rs`, errors and determinism.

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Adam, Evaluation, GradientDescent, Lbfgs, OptimizeError, OptimizeResult, Optimizer, Spsa,
    StopReason,
};
use qcore_sim::SeededRng;
use std::convert::Infallible;

/// `f(x) = ½ Σ cᵢ xᵢ²`, gradient `cᵢ xᵢ`.
fn quadratic(c: Vec<f64>) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x| {
        let value = 0.5 * x.iter().zip(&c).map(|(v, c)| c * v * v).sum::<f64>();
        let gradient = x.iter().zip(&c).map(|(v, c)| c * v).collect();
        Ok(Evaluation::with_gradient(value, gradient))
    }
}

fn rosenbrock(x: &[f64]) -> Result<Evaluation, Infallible> {
    let (a, b) = (x[0], x[1]);
    let value = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
    let gradient = vec![
        -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
        200.0 * (b - a * a),
    ];
    Ok(Evaluation::with_gradient(value, gradient))
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
    }
}

fn run<O: Optimizer>(
    optimizer: &O,
    mut cost: impl FnMut(&[f64]) -> Result<Evaluation, Infallible>,
    start: &[f64],
) -> OptimizeResult {
    optimizer.minimize(&mut cost, start).expect("run succeeds")
}

// --- Closed-form first steps -------------------------------------------------

#[test]
fn gradient_descent_two_steps_by_hand() {
    // c = (1, 4), x₀ = (1, 2), g₀ = (1, 8): x₁ = (0.9, 1.2); g₁ = (0.9, 4.8): x₂ = (0.81, 0.72).
    let optimizer = GradientDescent {
        learning_rate: 0.1,
        max_iterations: 2,
        gradient_tolerance: 0.0,
        ..Default::default()
    };
    let result = run(&optimizer, quadratic(vec![1.0, 4.0]), &[1.0, 2.0]);
    close(&result.x, &[0.81, 0.72], 1e-15);
    assert_eq!(result.iterations, 2);
    assert_eq!(result.evaluations, 3);
    assert_eq!(result.reason, StopReason::MaxIterations);
    assert!(!result.converged);
    assert_eq!(result.history.len(), 3);
    assert_eq!(result.history[0].value, 0.5 * (1.0 + 4.0 * 4.0));
}

#[test]
fn momentum_three_steps_by_hand() {
    // v₁ = −0.1·g₀ = (−0.1, −0.8), x₁ = (0.9, 1.2); g₁ = (0.9, 4.8);
    // v₂ = 0.5·v₁ − 0.1·g₁ = (−0.14, −0.88), x₂ = (0.76, 0.32); g₂ = (0.76, 1.28);
    // v₃ = 0.5·v₂ − 0.1·g₂ = (−0.146, −0.568), x₃ = (0.614, −0.248). The third step is
    // where a velocity that is not accumulated (v ← −η·g, x += v + μ·v_old) differs.
    let optimizer = GradientDescent {
        learning_rate: 0.1,
        momentum: 0.5,
        max_iterations: 3,
        gradient_tolerance: 0.0,
        ..Default::default()
    };
    let result = run(&optimizer, quadratic(vec![1.0, 4.0]), &[1.0, 2.0]);
    close(&result.x, &[0.614, -0.248], 1e-15);
}

#[test]
fn adam_two_steps_by_hand() {
    let (lr, b1, b2, eps) = (0.1f64, 0.9f64, 0.999f64, 1e-8f64);
    let optimizer = Adam {
        learning_rate: lr,
        max_iterations: 2,
        gradient_tolerance: 0.0,
        ..Default::default()
    };
    let result = run(&optimizer, quadratic(vec![1.0, 4.0]), &[1.0, 2.0]);

    // Independent worked recursion with `powi` for the bias correction.
    let c = [1.0, 4.0];
    let mut x = [1.0, 2.0];
    let (mut m, mut s) = ([0.0; 2], [0.0; 2]);
    for t in 1..=2 {
        let g = [c[0] * x[0], c[1] * x[1]];
        for i in 0..2 {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            s[i] = b2 * s[i] + (1.0 - b2) * g[i] * g[i];
            let m_hat = m[i] / (1.0 - b1.powi(t));
            let s_hat = s[i] / (1.0 - b2.powi(t));
            x[i] -= lr * m_hat / (s_hat.sqrt() + eps);
        }
        if t == 1 {
            // The first step is lr·sign(g) up to ε: the bias correction at work.
            close(&x, &[0.9, 1.9], 1e-7);
        }
    }
    close(&result.x, &x, 1e-12);
}

// --- Convex quadratics -------------------------------------------------------

#[test]
fn gradient_descent_and_momentum_reach_quadratic_minima() {
    let well = vec![1.0, 2.0, 3.0];
    let ill = vec![1.0, 10.0, 30.0, 100.0];
    for (c, lr, momentum, limit) in [
        (well.clone(), 0.2, 0.0, 2000),
        (well, 0.1, 0.5, 2000),
        (ill.clone(), 0.015, 0.0, 5000),
        (ill, 0.01, 0.5, 5000),
    ] {
        let n = c.len();
        let optimizer = GradientDescent {
            learning_rate: lr,
            momentum,
            max_iterations: limit,
            gradient_tolerance: 1e-10,
            ..Default::default()
        };
        let result = run(&optimizer, quadratic(c), &vec![1.0; n]);
        assert!(result.converged, "{:?}", result.reason);
        close(&result.x, &vec![0.0; n], 1e-6);
    }
}

#[test]
fn adam_reaches_quadratic_minima() {
    for c in [vec![1.0, 2.0, 3.0], vec![1.0, 10.0, 30.0, 100.0]] {
        let n = c.len();
        let optimizer = Adam {
            learning_rate: 0.05,
            max_iterations: 20_000,
            gradient_tolerance: 1e-9,
            ..Default::default()
        };
        let result = run(&optimizer, quadratic(c), &vec![1.0; n]);
        close(&result.x, &vec![0.0; n], 1e-6);
    }
}

#[test]
fn lbfgs_reaches_quadratic_minima() {
    let well = vec![1.0, 2.0, 3.0];
    let result = run(&Lbfgs::default(), quadratic(well), &[1.0, 1.0, 1.0]);
    assert!(result.converged);
    assert!(result.iterations <= 2 * 3 + 5, "{}", result.iterations);
    close(&result.x, &[0.0; 3], 1e-6);

    let ill = vec![1.0, 10.0, 30.0, 100.0];
    let result = run(&Lbfgs::default(), quadratic(ill), &[1.0; 4]);
    assert!(result.converged);
    close(&result.x, &[0.0; 4], 1e-6);
}

#[test]
fn lbfgs_skips_pairs_without_positive_curvature() {
    // f = (a² − 1)² + b² + 0.3a has a region of negative curvature around a = 0. From
    // (0.05, 1) a step crosses it; a pair stored without the sᵀy check changes the
    // path, so the run's length is pinned (the arithmetic is deterministic).
    let mut cost = |x: &[f64]| {
        let (a, b) = (x[0], x[1]);
        Ok::<_, Infallible>(Evaluation::with_gradient(
            (a * a - 1.0).powi(2) + b * b + 0.3 * a,
            vec![4.0 * a * (a * a - 1.0) + 0.3, 2.0 * b],
        ))
    };
    let result = Lbfgs::default().minimize(&mut cost, &[0.05, 1.0]).unwrap();
    assert!(result.converged);
    assert_eq!((result.iterations, result.evaluations), (10, 12));
}

// --- Rosenbrock --------------------------------------------------------------

#[test]
fn lbfgs_solves_rosenbrock() {
    let result = run(&Lbfgs::default(), rosenbrock, &[-1.2, 1.0]);
    assert!(result.converged, "{:?}", result.reason);
    close(&result.x, &[1.0, 1.0], 1e-6);
}

#[test]
fn adam_solves_rosenbrock() {
    let optimizer = Adam {
        learning_rate: 0.02,
        max_iterations: 10_000,
        gradient_tolerance: 0.0,
        ..Default::default()
    };
    let result = run(&optimizer, rosenbrock, &[-1.2, 1.0]);
    close(&result.x, &[1.0, 1.0], 1e-3);
}

// --- SPSA --------------------------------------------------------------------

#[test]
fn spsa_first_step_follows_the_seeded_perturbation() {
    // f(x) = w·x is linear, so the estimate is exactly (w·Δ)·Δ and x₁ = x₀ − a₀(w·Δ)Δ.
    let w = [0.5, -2.0, 1.5];
    let optimizer = Spsa {
        max_iterations: 1,
        seed: 42,
        ..Default::default()
    };
    let mut cost = |x: &[f64]| {
        Ok::<_, Infallible>(Evaluation::value_only(
            x.iter().zip(&w).map(|(a, b)| a * b).sum(),
        ))
    };
    let result = optimizer.minimize(&mut cost, &[1.0, 1.0, 1.0]).unwrap();

    let mut rng = SeededRng::new(42);
    let delta: Vec<f64> = (0..3)
        .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
        .collect();
    let a0 = 0.2 / (10.0f64 + 1.0).powf(0.602);
    let slope: f64 = w.iter().zip(&delta).map(|(a, b)| a * b).sum();
    let expected: Vec<f64> = delta.iter().map(|d| 1.0 - a0 * slope * d).collect();
    close(&result.x, &expected, 1e-12);
    assert_eq!(result.evaluations, 3);
    assert_eq!(result.iterations, 1);
    assert!(!result.converged);
    assert!(result.history.iter().all(|s| s.gradient_norm.is_none()));
}

fn noisy_quadratic(seed: u64) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    let mut rng = SeededRng::new(seed);
    use qcore_sim::RandomSource;
    move |x| {
        let value = x.iter().map(|v| v * v).sum::<f64>() + 0.01 * (rng.next_f64() - 0.5);
        Ok(Evaluation::value_only(value))
    }
}

#[test]
fn spsa_descends_a_noisy_quadratic_and_is_reproducible() {
    let optimizer = Spsa {
        a: 0.5,
        max_iterations: 500,
        seed: 3,
        ..Default::default()
    };
    let a = run(&optimizer, noisy_quadratic(7), &[1.0, -1.0, 1.0]);
    let b = run(&optimizer, noisy_quadratic(7), &[1.0, -1.0, 1.0]);
    assert_eq!(a, b);
    assert!(a.value < 0.05, "{}", a.value);
    assert_eq!(a.evaluations, 2 * 500 + 1);

    let other = Spsa {
        seed: 4,
        ..optimizer
    };
    let c = run(&other, noisy_quadratic(7), &[1.0, -1.0, 1.0]);
    assert_ne!(a.x, c.x);
}

// --- VQE ---------------------------------------------------------------------

fn vqe_problem() -> (Circuit, Observable) {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]).unwrap();
    let mut ansatz = Circuit::new(2, 0);
    ansatz
        .ry(Angle::param(0), 0)
        .unwrap()
        .ry(Angle::param(1), 1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .ry(Angle::param(2), 0)
        .unwrap()
        .ry(Angle::param(3), 1)
        .unwrap();
    (ansatz, h)
}

#[test]
fn lbfgs_finds_the_vqe_ground_energy() {
    let (ansatz, h) = vqe_problem();
    let mut cost = |x: &[f64]| {
        let g = qcore_rt::gradient(&ansatz, &h, x)?;
        Ok::<_, qcore_sim::SimError>(Evaluation::with_gradient(g.value, g.gradient))
    };
    let result = Lbfgs::default()
        .minimize(&mut cost, &[0.5, -0.5, 0.5, -0.5])
        .unwrap();
    assert!((result.value + std::f64::consts::SQRT_2).abs() < 1e-6);
}

#[test]
fn spsa_on_shots_finds_the_vqe_ground_energy_within_five_sigma() {
    let (ansatz, h) = vqe_problem();
    let shots = 4000;
    let mut calls = 0u64;
    let mut last_error = f64::NAN;
    let mut cost = |x: &[f64]| {
        let bound = ansatz.bind(x).expect("bound");
        calls += 1;
        let e = qcore_rt::estimate(&bound, &h, shots, 1000 + calls).expect("estimate");
        last_error = e.std_error;
        Ok::<_, Infallible>(Evaluation::value_only(e.value))
    };
    let optimizer = Spsa {
        a: 0.6,
        max_iterations: 300,
        seed: 5,
        ..Default::default()
    };
    let result = optimizer
        .minimize(&mut cost, &[0.5, -0.5, 0.5, -0.5])
        .unwrap();
    // The final value is one estimate: compare it with the exact energy at the
    // returned parameters within five standard errors.
    let exact = qcore_rt::gradient(&ansatz, &h, &result.x).unwrap().value;
    assert!(
        (result.value - exact).abs() <= 5.0 * last_error,
        "{} vs {exact} (σ = {last_error})",
        result.value
    );
    assert!(exact < -1.3, "{exact}");
}

// --- Errors ------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Boom;

#[test]
fn errors_are_reported() {
    // The cost function's own error passes through.
    let mut failing = |_: &[f64]| Err::<Evaluation, _>(Boom);
    assert!(matches!(
        Adam::default().minimize(&mut failing, &[1.0]),
        Err(OptimizeError::Cost(Boom))
    ));

    // A value-only cost: SPSA works, the others refuse.
    let mut value_only = |x: &[f64]| Ok::<_, Infallible>(Evaluation::value_only(x[0] * x[0]));
    assert!(matches!(
        GradientDescent::default().minimize(&mut value_only, &[1.0]),
        Err(OptimizeError::GradientRequired)
    ));
    assert!(matches!(
        Adam::default().minimize(&mut value_only, &[1.0]),
        Err(OptimizeError::GradientRequired)
    ));
    assert!(matches!(
        Lbfgs::default().minimize(&mut value_only, &[1.0]),
        Err(OptimizeError::GradientRequired)
    ));
    assert!(Spsa::default().minimize(&mut value_only, &[1.0]).is_ok());

    // A gradient of the wrong length, and values that are not finite.
    let mut short = |_: &[f64]| Ok::<_, Infallible>(Evaluation::with_gradient(1.0, vec![0.0]));
    assert!(matches!(
        Lbfgs::default().minimize(&mut short, &[1.0, 2.0]),
        Err(OptimizeError::DimensionMismatch {
            expected: 2,
            got: 1
        })
    ));
    let mut nan = |_: &[f64]| Ok::<_, Infallible>(Evaluation::with_gradient(f64::NAN, vec![0.0]));
    assert!(matches!(
        Adam::default().minimize(&mut nan, &[1.0]),
        Err(OptimizeError::NonFinite)
    ));
    let mut nan_gradient =
        |_: &[f64]| Ok::<_, Infallible>(Evaluation::with_gradient(1.0, vec![f64::INFINITY]));
    assert!(matches!(
        Adam::default().minimize(&mut nan_gradient, &[1.0]),
        Err(OptimizeError::NonFinite)
    ));
    assert!(matches!(
        Spsa::default().minimize(&mut value_only, &[f64::NAN]),
        Err(OptimizeError::NonFinite)
    ));
}

#[test]
fn invalid_options_and_empty_starts_are_refused() {
    let mut cost = quadratic(vec![1.0]);
    let bad_gd = [
        GradientDescent {
            learning_rate: 0.0,
            ..Default::default()
        },
        GradientDescent {
            momentum: 1.0,
            ..Default::default()
        },
        GradientDescent {
            gradient_tolerance: -1.0,
            ..Default::default()
        },
    ];
    for o in bad_gd {
        assert!(matches!(
            o.minimize(&mut cost, &[1.0]),
            Err(OptimizeError::InvalidOptions(_))
        ));
    }
    assert!(matches!(
        Adam {
            beta2: 1.0,
            ..Default::default()
        }
        .minimize(&mut cost, &[1.0]),
        Err(OptimizeError::InvalidOptions(_))
    ));
    assert!(matches!(
        Lbfgs {
            memory: 0,
            ..Default::default()
        }
        .minimize(&mut cost, &[1.0]),
        Err(OptimizeError::InvalidOptions(_))
    ));
    assert!(matches!(
        Spsa {
            c: f64::NAN,
            ..Default::default()
        }
        .minimize(&mut cost, &[1.0]),
        Err(OptimizeError::InvalidOptions(_))
    ));
    assert!(matches!(
        Adam::default().minimize(&mut cost, &[]),
        Err(OptimizeError::InvalidOptions(_))
    ));
}

#[test]
fn the_cost_function_is_called_once_at_a_stationary_start() {
    let result = run(&Lbfgs::default(), quadratic(vec![1.0, 2.0]), &[0.0, 0.0]);
    assert_eq!(result.evaluations, 1);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.reason, StopReason::GradientTolerance);
    assert!(result.converged);
}

#[test]
fn value_tolerance_stops_a_run() {
    let optimizer = GradientDescent {
        learning_rate: 0.1,
        gradient_tolerance: 0.0,
        value_tolerance: 1e-6,
        ..Default::default()
    };
    let result = run(&optimizer, quadratic(vec![1.0]), &[1.0]);
    assert_eq!(result.reason, StopReason::ValueTolerance);
    assert!(result.converged);
}

// --- Determinism -------------------------------------------------------------

#[test]
fn repeated_runs_match_bitwise() {
    let (ansatz, h) = vqe_problem();
    let solve = || {
        let mut cost = |x: &[f64]| {
            let g = qcore_rt::gradient(&ansatz, &h, x)?;
            Ok::<_, qcore_sim::SimError>(Evaluation::with_gradient(g.value, g.gradient))
        };
        let start = [0.5, -0.5, 0.5, -0.5];
        (
            Lbfgs::default().minimize(&mut cost, &start).unwrap(),
            Adam::default().minimize(&mut cost, &start).unwrap(),
        )
    };
    assert_eq!(solve(), solve());
}
