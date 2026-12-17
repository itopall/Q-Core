//! The damped Newton optimizer (`docs/natural-gradient-newton.md` D4).

use qcore_rt::optimize::{
    Evaluation, Newton, OptimizeError, OptimizeResult, Optimizer, StopReason,
};
use std::convert::Infallible;

/// A cost with an analytic gradient and Hessian (`n × n`, row-major).
type Analytic = fn(&[f64]) -> (f64, Vec<f64>, Vec<f64>);

/// One evaluation the optimizer asked for.
struct Call {
    x: Vec<f64>,
    value: f64,
    gradient: Vec<f64>,
}

/// Runs `newton` on `f` from `start`, recording every evaluation.
fn run(newton: &Newton, f: Analytic, start: &[f64]) -> (OptimizeResult, Vec<Call>) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient, hessian) = f(x);
        calls.push(Call {
            x: x.to_vec(),
            value,
            gradient: gradient.clone(),
        });
        Ok(Evaluation::with_hessian(value, gradient, hessian))
    };
    let result = newton.minimize(&mut cost, start).unwrap();
    (result, calls)
}

/// The iterates of a run: the evaluations whose values are the history's, in order.
fn iterates<'a>(result: &OptimizeResult, calls: &'a [Call]) -> Vec<&'a Call> {
    let mut next = 0;
    result
        .history
        .iter()
        .map(|step| {
            let i = next
                + calls[next..]
                    .iter()
                    .position(|c| c.value.to_bits() == step.value.to_bits())
                    .unwrap();
            next = i + 1;
            &calls[i]
        })
        .collect()
}

/// Every accepted step satisfies `f(x + αp) ≤ f(x) + 10⁻⁴·∇f(x)ᵀ(αp)`, so the values
/// decrease.
fn assert_armijo(path: &[&Call]) {
    for pair in path.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let slope: f64 = a
            .gradient
            .iter()
            .zip(b.x.iter().zip(&a.x))
            .map(|(g, (xb, xa))| g * (xb - xa))
            .sum();
        assert!(slope < 0.0, "not a descent step: {slope}");
        assert!(
            b.value <= a.value + 1e-4 * slope,
            "{} > {}",
            b.value,
            a.value
        );
    }
}

fn distance(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
}

/// A symmetric positive definite `A` (diagonally dominant) and `x*`, with `b = A x*`.
const A: [[f64; 5]; 5] = [
    [6.0, 1.0, 0.5, 0.0, -1.0],
    [1.0, 5.0, -0.5, 1.0, 0.0],
    [0.5, -0.5, 4.0, 0.5, 1.0],
    [0.0, 1.0, 0.5, 3.5, -0.5],
    [-1.0, 0.0, 1.0, -0.5, 4.5],
];
const X_STAR: [f64; 5] = [1.0, -2.0, 0.5, 3.0, -1.5];

/// `½xᵀAx − bᵀx`.
fn quadratic(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let b: Vec<f64> = A
        .iter()
        .map(|row| row.iter().zip(&X_STAR).map(|(a, s)| a * s).sum())
        .collect();
    let ax: Vec<f64> = A
        .iter()
        .map(|row| row.iter().zip(x).map(|(a, xi)| a * xi).sum())
        .collect();
    let value = 0.5 * ax.iter().zip(x).map(|(a, xi)| a * xi).sum::<f64>()
        - b.iter().zip(x).map(|(b, xi)| b * xi).sum::<f64>();
    let gradient = ax.iter().zip(&b).map(|(a, b)| a - b).collect();
    (value, gradient, A.concat())
}

#[test]
fn a_convex_quadratic_is_solved_in_one_step() {
    let (result, calls) = run(&Newton::default(), quadratic, &[0.0; 5]);
    assert_eq!(result.reason, StopReason::GradientTolerance);
    assert_eq!(result.iterations, 1);
    // The start and one trial at `α = 1`: `τ = 0`, so the step is the pure Newton step.
    assert_eq!(calls.len(), 2);
    assert!(distance(&result.x, &X_STAR) < 1e-12, "{:?}", result.x);
}

fn rosenbrock(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let (a, b) = (x[0], x[1]);
    let value = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
    let gradient = vec![
        -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
        200.0 * (b - a * a),
    ];
    let hessian = vec![
        2.0 - 400.0 * (b - 3.0 * a * a),
        -400.0 * a,
        -400.0 * a,
        200.0,
    ];
    (value, gradient, hessian)
}

#[test]
fn rosenbrock_converges_quadratically_with_armijo_steps() {
    let (result, calls) = run(&Newton::default(), rosenbrock, &[-1.2, 1.0]);
    assert!(result.converged, "{:?}", result.reason);
    assert!(distance(&result.x, &[1.0, 1.0]) < 1e-6, "{:?}", result.x);
    let path = iterates(&result, &calls);
    assert_armijo(&path);

    // Near the minimum `‖e_{k+1}‖ / ‖e_k‖²` stays bounded (quadratic convergence; it
    // is 2 to 18 here, where a linearly converging method's ratio grows as `1/‖e_k‖`).
    let errors: Vec<f64> = path.iter().map(|c| distance(&c.x, &[1.0, 1.0])).collect();
    let mut checked = 0;
    for pair in errors.windows(2) {
        if pair[0] < 1e-2 && pair[1] > 1e-12 {
            let ratio = pair[1] / (pair[0] * pair[0]);
            assert!(ratio < 100.0, "ratio {ratio} at errors {pair:?}");
            checked += 1;
        }
    }
    assert!(checked >= 2, "too few steps near the minimum: {errors:?}");
}

/// `x² − y² + y⁴`: a saddle at the origin, minima at `(0, ±1/√2)`.
fn saddle(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let (a, b) = (x[0], x[1]);
    let value = a * a - b * b + b.powi(4);
    let gradient = vec![2.0 * a, -2.0 * b + 4.0 * b.powi(3)];
    let hessian = vec![2.0, 0.0, 0.0, -2.0 + 12.0 * b * b];
    (value, gradient, hessian)
}

#[test]
fn a_negative_diagonal_is_damped_past_the_saddle() {
    let (result, calls) = run(&Newton::default(), saddle, &[0.5, 0.01]);
    assert!(result.converged, "{:?}", result.reason);
    let minimum = [0.0, std::f64::consts::FRAC_1_SQRT_2.copysign(result.x[1])];
    assert!(distance(&result.x, &minimum) < 1e-6, "{:?}", result.x);
    assert_armijo(&iterates(&result, &calls));
}

/// `x² + y² + 3xy + x⁴ + y⁴`: the Hessian `[[2, 3], [3, 2]]` at the origin is indefinite
/// with a positive diagonal; minima at `±(1/2, −1/2)`.
fn positive_diagonal(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let (a, b) = (x[0], x[1]);
    let value = a * a + b * b + 3.0 * a * b + a.powi(4) + b.powi(4);
    let gradient = vec![
        2.0 * a + 3.0 * b + 4.0 * a.powi(3),
        2.0 * b + 3.0 * a + 4.0 * b.powi(3),
    ];
    let hessian = vec![2.0 + 12.0 * a * a, 3.0, 3.0, 2.0 + 12.0 * b * b];
    (value, gradient, hessian)
}

#[test]
fn an_indefinite_hessian_with_a_positive_diagonal_is_damped() {
    let (result, calls) = run(&Newton::default(), positive_diagonal, &[0.1, -0.05]);
    assert!(result.converged, "{:?}", result.reason);
    assert!(distance(&result.x, &[0.5, -0.5]) < 1e-6, "{:?}", result.x);
    assert_armijo(&iterates(&result, &calls));
}

#[test]
fn a_cost_without_a_hessian_fails_after_one_evaluation() {
    let mut calls = 0;
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        calls += 1;
        let (value, gradient, _) = quadratic(x);
        Ok(Evaluation::with_gradient(value, gradient))
    };
    let result = Newton::default().minimize(&mut cost, &[0.0; 5]);
    assert!(matches!(result, Err(OptimizeError::HessianRequired)));
    assert_eq!(calls, 1);
}

#[test]
fn a_hessian_of_the_wrong_length_is_a_mismatch() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient, _) = rosenbrock(x);
        Ok(Evaluation::with_hessian(
            value,
            gradient,
            vec![1.0, 0.0, 1.0],
        ))
    };
    assert!(matches!(
        Newton::default().minimize(&mut cost, &[-1.2, 1.0]),
        Err(OptimizeError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
}

#[test]
fn invalid_options_are_refused() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient, hessian) = rosenbrock(x);
        Ok(Evaluation::with_hessian(value, gradient, hessian))
    };
    for newton in [
        Newton {
            gradient_tolerance: -1.0,
            ..Newton::default()
        },
        Newton {
            value_tolerance: f64::NAN,
            ..Newton::default()
        },
    ] {
        assert!(matches!(
            newton.minimize(&mut cost, &[-1.2, 1.0]),
            Err(OptimizeError::InvalidOptions(_))
        ));
    }
}

#[test]
fn runs_are_reproducible() {
    let a = run(&Newton::default(), rosenbrock, &[-1.2, 1.0]).0;
    let b = run(&Newton::default(), rosenbrock, &[-1.2, 1.0]).0;
    assert_eq!(a, b);
}
