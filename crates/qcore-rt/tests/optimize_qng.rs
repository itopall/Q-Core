//! The quantum natural-gradient optimizer (`docs/natural-gradient-newton.md` D3).

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, OptimizeError, Optimizer, Qng, StopReason};
use std::cell::RefCell;
use std::convert::Infallible;

/// The VQE problem of `examples/natural_gradient.rs`.
fn problem() -> (Circuit, Observable) {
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

const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];
const STEP: f64 = 0.1;
const EPS: f64 = 1e-3;

#[test]
fn a_fixed_step_reproduces_the_m23_example_loop_bitwise() {
    let (ansatz, h) = problem();
    let steps = 90;
    // The loop of `natural_gradient.rs` before M24 moved it onto `Qng`.
    let mut x = START.to_vec();
    let mut values = Vec::new();
    for _ in 0..steps {
        let r = qcore_rt::natural_gradient(&ansatz, &h, &x, EPS).unwrap();
        values.push(r.value);
        for (xi, d) in x.iter_mut().zip(r.direction) {
            *xi -= STEP * d;
        }
    }
    values.push(qcore_rt::gradient(&ansatz, &h, &x).unwrap().value);

    let qng = Qng {
        learning_rate: STEP,
        regularization: EPS,
        max_iterations: steps,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let result = qng
        .minimize(
            &mut |p: &[f64]| qcore_rt::metric_evaluation(&ansatz, &h, p),
            &START,
        )
        .unwrap();
    assert_eq!(result.reason, StopReason::MaxIterations);
    assert_eq!(result.iterations, steps);
    assert_eq!(result.evaluations, steps + 1);
    let got: Vec<u64> = result.history.iter().map(|s| s.value.to_bits()).collect();
    let want: Vec<u64> = values.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, want);
    let got_x: Vec<u64> = result.x.iter().map(|v| v.to_bits()).collect();
    let want_x: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_x, want_x);
    assert!(
        result.value + std::f64::consts::SQRT_2 < 1e-6,
        "{}",
        result.value
    );
}

/// `f = ½ Σ c_i x_i²` with an identity metric, so `d = ∇f` at `ε = 0`; a step `η = 1`
/// overshoots along the stiff axis (`c = 4`).
const C: [f64; 2] = [4.0, 0.5];

fn quadratic(x: &[f64]) -> (f64, Vec<f64>) {
    let value = 0.5 * (C[0] * x[0] * x[0] + C[1] * x[1] * x[1]);
    (value, vec![C[0] * x[0], C[1] * x[1]])
}

const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

#[test]
fn backtracking_steps_satisfy_armijo_and_never_read_a_rejected_metric() {
    let start = [1.0, 1.0];
    let (f0, _) = quadratic(&start);
    let log = RefCell::new(Vec::new());
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient) = quadratic(x);
        log.borrow_mut().push((x.to_vec(), value, gradient.clone()));
        // A point above the start is always rejected; it carries no metric (D2).
        Ok(if value > f0 {
            Evaluation::with_gradient(value, gradient)
        } else {
            Evaluation::with_metric(value, gradient, IDENTITY.to_vec())
        })
    };
    let qng = Qng {
        learning_rate: 1.0,
        regularization: 0.0,
        backtracking: true,
        max_iterations: 200,
        gradient_tolerance: 1e-10,
        ..Qng::default()
    };
    let result = qng.minimize(&mut cost, &start).unwrap();
    assert_eq!(result.reason, StopReason::GradientTolerance);
    assert!(result.x.iter().all(|v| v.abs() < 1e-9), "{:?}", result.x);

    // Recover each iterate from the log by its value, then check its step.
    let log = log.into_inner();
    assert!(log.iter().any(|(_, v, _)| *v > f0), "no trial overshot");
    let iterates: Vec<&(Vec<f64>, f64, Vec<f64>)> = result
        .history
        .iter()
        .map(|s| log.iter().find(|(_, v, _)| *v == s.value).unwrap())
        .collect();
    for pair in iterates.windows(2) {
        let (x, f, g) = pair[0];
        let (y, fy, _) = pair[1];
        assert!(fy < f, "value rose: {f} -> {fy}");
        // d = g, so the step is α = (x − y) / g in any component with g ≠ 0.
        let i = if g[0].abs() > g[1].abs() { 0 } else { 1 };
        let alpha = (x[i] - y[i]) / g[i];
        let halvings = (1.0 / alpha).log2().round();
        assert!(
            (alpha - 0.5f64.powf(halvings)).abs() < 1e-12 * alpha,
            "α = {alpha}"
        );
        let slope: f64 = g.iter().map(|v| v * v).sum();
        assert!(
            *fy <= f - 1e-4 * alpha * slope,
            "Armijo fails at α = {alpha}"
        );
    }
}

#[test]
fn a_fixed_step_without_backtracking_overshoots() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient) = quadratic(x);
        Ok(Evaluation::with_metric(value, gradient, IDENTITY.to_vec()))
    };
    let qng = Qng {
        learning_rate: 1.0,
        regularization: 0.0,
        max_iterations: 20,
        ..Qng::default()
    };
    let result = qng.minimize(&mut cost, &[1.0, 1.0]).unwrap();
    assert_eq!(result.reason, StopReason::MaxIterations);
    assert!(result.history[1].value > result.history[0].value);
}

/// Two rotations about the same axis: the metric is singular.
fn redundant() -> (Circuit, Observable) {
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .ry(Angle::param(1), 0)
        .unwrap();
    (c, Observable::from_labels(&[("Z", 1.0)]).unwrap())
}

#[test]
fn a_redundant_parameter_needs_regularization() {
    let (c, z) = redundant();
    let mut cost = |x: &[f64]| qcore_rt::metric_evaluation(&c, &z, x);
    let plain = Qng {
        regularization: 0.0,
        ..Qng::default()
    };
    assert!(matches!(
        plain.minimize(&mut cost, &[0.3, 0.4]),
        Err(OptimizeError::NotPositiveDefinite { pivot: 1 })
    ));
    let regularized = Qng {
        learning_rate: 0.2,
        ..Qng::default()
    };
    let result = regularized.minimize(&mut cost, &[0.3, 0.4]).unwrap();
    assert!(result.converged, "{:?}", result.reason);
    // ⟨Z⟩ = cos(θ₀ + θ₁), minimum −1.
    assert!(result.value + 1.0 < 1e-6, "{}", result.value);
}

#[test]
fn a_cost_without_a_metric_fails_after_one_evaluation() {
    let mut calls = 0;
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        calls += 1;
        let (value, gradient) = quadratic(x);
        Ok(Evaluation::with_gradient(value, gradient))
    };
    let result = Qng::default().minimize(&mut cost, &[1.0, 1.0]);
    assert!(matches!(result, Err(OptimizeError::MetricRequired)));
    assert_eq!(calls, 1);
}

#[test]
fn a_metric_of_the_wrong_length_is_a_mismatch() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient) = quadratic(x);
        Ok(Evaluation::with_metric(
            value,
            gradient,
            vec![1.0, 0.0, 1.0],
        ))
    };
    assert!(matches!(
        Qng::default().minimize(&mut cost, &[1.0, 1.0]),
        Err(OptimizeError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
}

#[test]
fn invalid_options_are_refused() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient) = quadratic(x);
        Ok(Evaluation::with_metric(value, gradient, IDENTITY.to_vec()))
    };
    for qng in [
        Qng {
            learning_rate: 0.0,
            ..Qng::default()
        },
        Qng {
            regularization: -1.0,
            ..Qng::default()
        },
        Qng {
            regularization: f64::NAN,
            ..Qng::default()
        },
    ] {
        assert!(matches!(
            qng.minimize(&mut cost, &[1.0, 1.0]),
            Err(OptimizeError::InvalidOptions(_))
        ));
    }
}

#[test]
fn runs_are_reproducible() {
    let (ansatz, h) = problem();
    let qng = Qng {
        backtracking: true,
        learning_rate: 0.5,
        max_iterations: 40,
        ..Qng::default()
    };
    let run = || {
        qng.minimize(
            &mut |p: &[f64]| qcore_rt::metric_evaluation(&ansatz, &h, p),
            &START,
        )
        .unwrap()
    };
    assert_eq!(run(), run());
}
