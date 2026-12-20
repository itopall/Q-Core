//! QN-SPSA (`docs/shot-aware-optimization.md` D5): the first iterates against a direct
//! evaluation of D5's formulas on replayed perturbations, the VQE with exact fidelity,
//! errors and determinism. The Jacobi eigensolver's reconstruction tests are unit tests
//! in `src/linalg.rs`, since the solver is crate-private.

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Bounds, Evaluation, OptimizeError, OptimizeResult, Optimizer, QnSpsa, Request,
};
use qcore_sim::SeededRng;
use std::cell::RefCell;
use std::convert::Infallible;

const TOLERANCE: f64 = 1e-12;

/// The `(x, y)` arguments of each fidelity call, in call order.
type FidelityCalls = Vec<(Vec<f64>, Vec<f64>)>;

/// The ±1 draws of the documented stream (`Spsa`'s Rademacher helper).
fn draws(rng: &mut SeededRng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
        .collect()
}

/// A smooth, non-quadratic two-parameter cost.
fn f(x: &[f64]) -> f64 {
    x[0].sin() + 0.3 * x[0] * x[1] + x[1] * x[1] - 0.2 * x[1]
}

/// A fidelity-like kernel `exp(−½ dᵀ A d)`, `d = y − x`, whose second-order expansion
/// gives the metric `A / 2`-ish: smooth, symmetric, 1 at `y = x`.
fn fid(x: &[f64], y: &[f64]) -> f64 {
    let d0 = y[0] - x[0];
    let d1 = y[1] - x[1];
    (-0.5 * (2.0 * d0 * d0 + 1.2 * d0 * d1 + 1.0 * d1 * d1)).exp()
}

/// `|G|` of a symmetric 2 × 2 matrix in closed form, `√(G²) = (G² + |det G| I) /
/// √(tr G² + 2|det G|)`: independent of the optimizer's Jacobi solver.
fn abs_2x2(g: [f64; 4]) -> [f64; 4] {
    let [a, b, _, d] = g;
    let s = [a * a + b * b, a * b + b * d, a * b + b * d, b * b + d * d];
    let det = (a * d - b * b).abs();
    let denom = (s[0] + s[3] + 2.0 * det).sqrt();
    if denom == 0.0 {
        return [0.0; 4];
    }
    [
        (s[0] + det) / denom,
        s[1] / denom,
        s[2] / denom,
        (s[3] + det) / denom,
    ]
}

/// One reference iteration's outputs.
struct Reference {
    x_next: Vec<f64>,
    value: f64,
    /// The averaged metric `Ḡ_k` after this iteration.
    average: [f64; 4],
    cost_points: Vec<Vec<f64>>,
    fidelity_points: FidelityCalls,
}

/// D5's steps 1–6 for one iteration, written out directly for two parameters.
fn reference_iteration(
    opt: &QnSpsa,
    k: usize,
    x: &[f64],
    rng: &mut SeededRng,
    average: [f64; 4],
) -> Reference {
    let kf = k as f64;
    let a_k = opt.a / (opt.big_a + kf + 1.0).powf(opt.alpha);
    let c_k = opt.c / (kf + 1.0).powf(opt.gamma);
    let r = opt.resamplings as f64;
    let mut g_hat = [0.0; 2];
    let mut big_g_hat = [0.0; 4];
    let mut values = 0.0;
    let mut cost_points = Vec::new();
    let mut fidelity_points = Vec::new();
    let pairs: Vec<_> = (0..opt.resamplings)
        .map(|_| {
            let d1 = draws(rng, 2);
            let d2 = draws(rng, 2);
            (d1, d2)
        })
        .collect();
    for (d1, d2) in &pairs {
        let plus: Vec<f64> = (0..2).map(|i| x[i] + c_k * d1[i]).collect();
        let minus: Vec<f64> = (0..2).map(|i| x[i] - c_k * d1[i]).collect();
        let pp: Vec<f64> = (0..2).map(|i| x[i] + c_k * d1[i] + c_k * d2[i]).collect();
        let mp: Vec<f64> = (0..2).map(|i| x[i] - c_k * d1[i] + c_k * d2[i]).collect();
        let (fp, fm) = (f(&plus), f(&minus));
        values += fp + fm;
        for i in 0..2 {
            g_hat[i] += (fp - fm) / (2.0 * c_k) * d1[i] / r;
        }
        let delta_f = fid(x, &pp) - fid(x, &plus) - fid(x, &mp) + fid(x, &minus);
        for i in 0..2 {
            for l in 0..2 {
                big_g_hat[2 * i + l] +=
                    -0.5 * delta_f / (2.0 * c_k * c_k) * (d1[i] * d2[l] + d2[i] * d1[l]) / 2.0 / r;
            }
        }
        cost_points.push(plus.clone());
        cost_points.push(minus.clone());
        fidelity_points.push((x.to_vec(), pp));
        fidelity_points.push((x.to_vec(), plus));
        fidelity_points.push((x.to_vec(), mp));
        fidelity_points.push((x.to_vec(), minus));
    }
    let mut avg = [0.0; 4];
    for i in 0..4 {
        avg[i] = (kf * average[i] + big_g_hat[i]) / (kf + 1.0);
    }
    let abs = abs_2x2(avg);
    let m = [
        abs[0] + opt.regularization,
        abs[1],
        abs[2],
        abs[3] + opt.regularization,
    ];
    let det = m[0] * m[3] - m[1] * m[2];
    let step = [
        (m[3] * g_hat[0] - m[1] * g_hat[1]) / det,
        (-m[2] * g_hat[0] + m[0] * g_hat[1]) / det,
    ];
    Reference {
        x_next: vec![x[0] - a_k * step[0], x[1] - a_k * step[1]],
        value: values / (2.0 * r),
        average: avg,
        cost_points,
        fidelity_points,
    }
}

fn run_recorded(opt: &QnSpsa, start: &[f64]) -> (OptimizeResult, Vec<Vec<f64>>, FidelityCalls) {
    let cost_points = RefCell::new(Vec::new());
    let fidelity_points = RefCell::new(Vec::new());
    let mut cost = |x: &[f64]| {
        cost_points.borrow_mut().push(x.to_vec());
        Ok::<_, Infallible>(Evaluation::value_only(f(x)))
    };
    let mut fidelity = |x: &[f64], y: &[f64]| {
        fidelity_points.borrow_mut().push((x.to_vec(), y.to_vec()));
        Ok::<_, Infallible>(fid(x, y))
    };
    let result = opt
        .minimize_with_fidelity(&mut cost, &mut fidelity, start)
        .unwrap();
    (
        result,
        cost_points.into_inner(),
        fidelity_points.into_inner(),
    )
}

fn assert_close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < TOLERANCE, "{what}: {got:?} vs {want:?}");
    }
}

#[test]
fn first_three_iterates_follow_the_formulas() {
    let start = [0.4, -0.7];
    // Seed 3 gives an indefinite average metric within the first three iterations (checked
    // below), so `M` built from `Ḡ` instead of `|Ḡ|` changes an iterate.
    for resamplings in [1, 2] {
        let opt = QnSpsa {
            a: 0.3,
            c: 0.15,
            seed: 3,
            resamplings,
            regularization: 0.05,
            ..Default::default()
        };
        let mut rng = SeededRng::new(opt.seed);
        let mut x = start.to_vec();
        let mut average = [0.0; 4];
        let mut indefinite = false;
        let mut want_cost = Vec::new();
        let mut want_fidelity = Vec::new();
        for k in 0..3 {
            let reference = reference_iteration(&opt, k, &x, &mut rng, average);
            let run = QnSpsa {
                max_iterations: k + 1,
                ..opt.clone()
            };
            let (result, cost_points, fidelity_points) = run_recorded(&run, &start);
            want_cost.extend(reference.cost_points.iter().cloned());
            want_fidelity.extend(reference.fidelity_points.iter().cloned());

            assert_close(
                &result.x,
                &reference.x_next,
                &format!("r={resamplings} x_{}", k + 1),
            );
            assert!(
                (result.history[k].value - reference.value).abs() < TOLERANCE,
                "r={resamplings} value {k}: {} vs {}",
                result.history[k].value,
                reference.value
            );
            // 2r values per iteration, then the final one; 4r fidelities per iteration.
            assert_eq!(result.evaluations, 2 * resamplings * (k + 1) + 1);
            assert_eq!(cost_points.len(), want_cost.len() + 1);
            for (got, want) in cost_points.iter().zip(&want_cost) {
                assert_close(got, want, "cost point");
            }
            assert_close(
                &cost_points[want_cost.len()],
                &reference.x_next,
                "final point",
            );
            assert_eq!(fidelity_points.len(), want_fidelity.len());
            for ((gx, gy), (wx, wy)) in fidelity_points.iter().zip(&want_fidelity) {
                assert_close(gx, wx, "fidelity reference");
                assert_close(gy, wy, "fidelity point");
            }
            assert!(!result.converged);
            assert!(result.history.iter().all(|s| s.gradient_norm.is_none()));

            let [a, b, _, d] = reference.average;
            indefinite |= a * d - b * b < 0.0 || a + d < 0.0;
            average = reference.average;
            x = reference.x_next;
        }
        assert!(
            indefinite,
            "r={resamplings}: the case needs an average metric with a negative eigenvalue"
        );
    }
}

#[test]
fn value_trials_request_the_value_only() {
    let mut requests = Vec::new();
    let mut cost = |x: &[f64], request: &Request| {
        requests.push(request.clone());
        Ok::<_, Infallible>(Evaluation::value_only(f(x)))
    };
    let mut fidelity = |x: &[f64], y: &[f64]| Ok::<_, Infallible>(fid(x, y));
    let opt = QnSpsa {
        max_iterations: 4,
        ..Default::default()
    };
    let result = opt
        .minimize_with_fidelity_requested(&mut cost, &mut fidelity, &[0.1, 0.2])
        .unwrap();
    assert_eq!(requests.len(), result.evaluations);
    assert!(requests.iter().all(|r| *r == Request::value()));
}

#[test]
fn bounds_clip_every_point_and_iterate() {
    let bounds = Bounds::new(&[(Some(-0.1), Some(0.1)), (None, Some(0.0))]).unwrap();
    let opt = QnSpsa {
        a: 1.0,
        c: 0.3,
        max_iterations: 20,
        bounds: Some(bounds),
        ..Default::default()
    };
    let (result, cost_points, fidelity_points) = run_recorded(&opt, &[0.0, -0.05]);
    let inside = |p: &[f64]| (-0.1..=0.1).contains(&p[0]) && p[1] <= 0.0;
    assert!(cost_points.iter().all(|p| inside(p)));
    assert!(fidelity_points.iter().all(|(x, y)| inside(x) && inside(y)));
    assert!(inside(&result.x));
}

#[test]
fn same_seed_gives_the_same_run() {
    let opt = QnSpsa {
        max_iterations: 30,
        resamplings: 3,
        seed: 11,
        ..Default::default()
    };
    let (a, _, _) = run_recorded(&opt, &[0.3, 0.3]);
    let (b, _, _) = run_recorded(&opt, &[0.3, 0.3]);
    assert_eq!(a, b);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.x), bits(&b.x));
}

// --- VQE ---------------------------------------------------------------------

/// The VQE of `examples/vqe.rs`: ground energy `−√2`.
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
fn vqe_with_exact_fidelity_reaches_the_ground_energy() {
    let (ansatz, h) = vqe_problem();
    let mut cost = |x: &[f64]| {
        let bound = ansatz.bind(x).expect("bound");
        Ok::<_, qcore_sim::SimError>(Evaluation::value_only(qcore_rt::expectation(&bound, &h)?))
    };
    let mut fidelity = |x: &[f64], y: &[f64]| qcore_rt::fidelity(&ansatz, x, y);
    // With a = 0.5 and 300 iterations, seeds 0–7 all end within 1e-3 (seed 5: ~3e-6).
    let opt = QnSpsa {
        a: 0.5,
        max_iterations: 300,
        seed: 5,
        ..Default::default()
    };
    let result = opt
        .minimize_with_fidelity(&mut cost, &mut fidelity, &[0.5, -0.5, 0.5, -0.5])
        .unwrap();
    let ground = -std::f64::consts::SQRT_2;
    assert!(
        (result.value - ground).abs() < 1e-3,
        "{} vs {ground}",
        result.value
    );
}

// --- Errors ------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Boom;

#[test]
fn minimize_without_a_fidelity_fails_before_any_evaluation() {
    let mut calls = 0;
    let mut cost = |x: &[f64]| {
        calls += 1;
        Ok::<_, Infallible>(Evaluation::value_only(f(x)))
    };
    let result = QnSpsa::default().minimize(&mut cost, &[0.0, 0.0]);
    assert!(matches!(result, Err(OptimizeError::FidelityRequired)));
    let mut requested = |x: &[f64], _: &Request| {
        calls += 1;
        Ok::<_, Infallible>(Evaluation::value_only(f(x)))
    };
    let result = QnSpsa::default().minimize_requested(&mut requested, &[0.0, 0.0]);
    assert!(matches!(result, Err(OptimizeError::FidelityRequired)));
    assert_eq!(calls, 0);
}

#[test]
fn invalid_options_and_fidelity_failures_are_reported() {
    let mut cost = |x: &[f64]| Ok::<_, Boom>(Evaluation::value_only(f(x)));
    let mut fidelity = |x: &[f64], y: &[f64]| Ok::<_, Boom>(fid(x, y));
    for opt in [
        QnSpsa {
            regularization: 0.0,
            ..Default::default()
        },
        QnSpsa {
            regularization: f64::NAN,
            ..Default::default()
        },
        QnSpsa {
            resamplings: 0,
            ..Default::default()
        },
        QnSpsa {
            a: -1.0,
            ..Default::default()
        },
    ] {
        let result = opt.minimize_with_fidelity(&mut cost, &mut fidelity, &[0.0, 0.0]);
        assert!(
            matches!(result, Err(OptimizeError::InvalidOptions(_))),
            "{opt:?}"
        );
    }
    let mut failing = |_: &[f64], _: &[f64]| Err::<f64, _>(Boom);
    let result = QnSpsa::default().minimize_with_fidelity(&mut cost, &mut failing, &[0.0, 0.0]);
    assert!(matches!(result, Err(OptimizeError::Cost(Boom))));
    let mut nan = |_: &[f64], _: &[f64]| Ok::<_, Boom>(f64::NAN);
    let result = QnSpsa::default().minimize_with_fidelity(&mut cost, &mut nan, &[0.0, 0.0]);
    assert!(matches!(result, Err(OptimizeError::NonFinite)));
}
