//! M24 step 2 (`docs/natural-gradient-newton.md` D1, D2): the second-order fields of
//! `Evaluation`, `metric_evaluation`, and `natural_gradient` unchanged by the move of
//! its Cholesky solve.

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, OptimizeError};
use qcore_rt::Hessian;
use std::convert::Infallible;

/// The VQE problem of `examples/natural_gradient.rs`: a real-amplitude ansatz and
/// `H = ZZ + 0.5 (XI + IX)`.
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

/// The Cholesky solve of `gradient.rs` before M24 moved it, copied verbatim as the
/// bitwise reference.
fn old_cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    let floor = 1e-12 * scale;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum.is_nan() || sum <= floor {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

#[test]
fn constructors_fill_their_fields() {
    let v = Evaluation::value_only(1.0);
    assert_eq!((v.gradient, v.metric, v.hessian), (None, None, None));
    let g = Evaluation::with_gradient(1.0, vec![2.0]);
    assert_eq!(
        (g.gradient, g.metric, g.hessian),
        (Some(vec![2.0]), None, None)
    );
    let m = Evaluation::with_metric(1.0, vec![2.0], vec![3.0]);
    assert_eq!(
        (m.value, m.gradient, m.metric, m.hessian),
        (1.0, Some(vec![2.0]), Some(vec![3.0]), None)
    );
    let h = Evaluation::with_hessian(1.0, vec![2.0], vec![4.0]);
    assert_eq!(
        (h.value, h.gradient, h.metric, h.hessian),
        (1.0, Some(vec![2.0]), None, Some(vec![4.0]))
    );
}

#[test]
fn a_hessian_converts_into_an_evaluation() {
    let (circuit, observable) = problem();
    let exact: Hessian = qcore_rt::hessian(&circuit, &observable, &START).unwrap();
    let e = Evaluation::from(exact.clone());
    assert_eq!(e.value, exact.value);
    assert_eq!(e.gradient, Some(exact.gradient));
    assert_eq!(e.hessian, Some(exact.hessian));
    assert_eq!(e.metric, None);
}

#[test]
fn metric_evaluation_is_gradient_and_metric_tensor() {
    let (circuit, observable) = problem();
    let e = qcore_rt::metric_evaluation(&circuit, &observable, &START).unwrap();
    let g = qcore_rt::gradient(&circuit, &observable, &START).unwrap();
    let m = qcore_rt::metric_tensor(&circuit, &START).unwrap();
    assert_eq!(e.value.to_bits(), g.value.to_bits());
    assert_eq!(e.gradient, Some(g.gradient));
    assert_eq!(e.metric, Some(m));
    assert_eq!(e.hessian, None);
}

#[test]
fn natural_gradient_is_bitwise_unchanged() {
    let (circuit, observable) = problem();
    for &(eps, x) in &[
        (1e-3, START),
        (0.25, [0.1, 1.2, -0.7, 2.0]),
        (1e-6, [1.0, -2.0, 0.3, 0.0]),
    ] {
        let r = qcore_rt::natural_gradient(&circuit, &observable, &x, eps).unwrap();
        let n = r.gradient.len();
        let mut a = r.metric.clone();
        for i in 0..n {
            a[i * n + i] += eps;
        }
        let expected = old_cholesky_solve(&a, &r.gradient, n).unwrap();
        let got: Vec<u64> = r.direction.iter().map(|v| v.to_bits()).collect();
        let want: Vec<u64> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, want, "eps = {eps}, x = {x:?}");
    }
}

#[test]
fn natural_gradient_still_reports_a_singular_metric() {
    // A redundant parameter: two rotations about the same axis on one qubit.
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .ry(Angle::param(1), 0)
        .unwrap();
    let z = Observable::from_labels(&[("Z", 1.0)]).unwrap();
    let err = qcore_rt::natural_gradient(&c, &z, &[0.3, 0.4], 0.0).unwrap_err();
    assert!(
        matches!(err, qcore_sim::SimError::NotPositiveDefinite { pivot: 1 }),
        "{err:?}"
    );
}

#[test]
fn new_errors_have_messages() {
    let cases: [(OptimizeError<Infallible>, &str); 4] = [
        (
            OptimizeError::MetricRequired,
            "this optimizer needs a metric tensor",
        ),
        (
            OptimizeError::HessianRequired,
            "this optimizer needs a Hessian",
        ),
        (
            OptimizeError::DimensionMismatch {
                expected: 4,
                got: 3,
            },
            "gradient, metric, Hessian or constraint has 3 entries, expected 4",
        ),
        (
            OptimizeError::NotPositiveDefinite { pivot: 2 },
            "matrix is not positive definite at pivot 2",
        ),
    ];
    for (e, message) in cases {
        assert_eq!(e.to_string(), message);
    }
}
