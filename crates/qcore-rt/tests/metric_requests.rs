//! The metric in `Request`, the costs and `Qng` (`docs/shot-based-metrics.md` D4, D5).

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{Evaluation, OptimizeError, Optimizer, Qng, Request, StopReason};
use qcore_rt::{
    estimate_with_options, exact_cost, expectation, metric_tensor_approx, metric_tensor_shots,
    shot_cost, EstimateOptions, MetricApprox, ShotCost,
};
use qcore_sim::{SeededRng, StateVectorBackend};
use std::cell::RefCell;
use std::convert::Infallible;

/// The VQE problem of `examples/natural_gradient.rs`; its ground energy is `−√2`.
fn problem() -> (Circuit, Observable) {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]).unwrap();
    let mut c = Circuit::new(2, 0);
    c.ry(Angle::param(0), 0).unwrap();
    c.ry(Angle::param(1), 1).unwrap();
    c.cx(0, 1).unwrap();
    c.ry(Angle::param(2), 0).unwrap();
    c.ry(Angle::param(3), 1).unwrap();
    (c, h)
}

const X: [f64; 4] = [0.5, -0.5, 0.5, -0.5];
const APPROXES: [MetricApprox; 3] = [
    MetricApprox::Full,
    MetricApprox::BlockDiagonal,
    MetricApprox::Diagonal,
];

#[test]
fn exact_cost_returns_the_requested_part_of_the_metric() {
    let (c, h) = problem();
    let mut cost = exact_cost(&c, &h);
    for approx in APPROXES {
        let request = Request::value().metric(true).with_metric_approx(approx);
        let e = cost(&X, &request).unwrap();
        assert_eq!(
            e.metric.unwrap(),
            metric_tensor_approx(&c, &X, approx).unwrap()
        );
    }
    // Not asked for: not computed, whatever the approximation.
    let e = cost(
        &X,
        &Request::value().with_metric_approx(MetricApprox::Diagonal),
    )
    .unwrap();
    assert_eq!(e.metric, None);
}

#[test]
fn shot_cost_answers_a_metric_request_with_its_shots() {
    let backend = StateVectorBackend::default();
    let (c, h) = problem();
    let options = EstimateOptions::default();
    let groups = 2u64; // ZZ, and XI with IX
    for approx in APPROXES {
        let mut cost = shot_cost(&backend, &c, &h, 100, options, 6);
        let request = Request::value()
            .with_value_shots(Some(40))
            .metric(true)
            .with_metric_approx(approx)
            .with_metric_shots(Some(250));
        let e = cost(&X, &request).unwrap();
        // The metric's seed is the first draw of the second generator.
        let key = 0x6D65_7472_6963u64;
        let seed = SeededRng::new(6 ^ key).next_u64();
        let want = metric_tensor_shots(&backend, &c, &X, approx, 250, seed).unwrap();
        assert_eq!(e.metric.as_ref().unwrap(), &want.metric);
        assert_eq!(e.shots, Some(40 * groups + want.shots));
        assert!(want.shots > 0);
    }
    // `metric_shots` unset: `default_shots` per circuit.
    let mut cost = shot_cost(&backend, &c, &h, 64, options, 6);
    let e = cost(&X, &Request::value().metric(true)).unwrap();
    let seed = SeededRng::new(6 ^ 0x6D65_7472_6963).next_u64();
    let want = metric_tensor_shots(&backend, &c, &X, MetricApprox::Full, 64, seed).unwrap();
    assert_eq!(e.metric.unwrap(), want.metric);
    assert_eq!(e.shots, Some(64 * groups + want.shots));
}

#[test]
fn metric_requests_leave_the_value_and_gradient_draws_alone() {
    let backend = StateVectorBackend::default();
    let (c, h) = problem();
    let options = EstimateOptions::default();
    let mut plain = shot_cost(&backend, &c, &h, 200, options, 8);
    let mut asking = shot_cost(&backend, &c, &h, 200, options, 8);
    let mut owned = ShotCost::new(backend.clone(), c.clone(), h.clone(), 200, options, 8);
    for call in 0..3 {
        let a = plain(&X, &Request::with_gradient()).unwrap();
        let request = Request::with_gradient().metric(call != 1);
        let b = asking(&X, &request).unwrap();
        let o = owned.evaluate(&X, &request).unwrap();
        assert_eq!(a.value.to_bits(), b.value.to_bits(), "call {call}");
        assert_eq!(a.gradient, b.gradient, "call {call}");
        assert_eq!(b, o, "call {call}");
        assert_eq!(b.metric.is_some(), call != 1);
    }
}

#[test]
fn the_value_draws_are_those_of_v0_19_0() {
    // Seeds 0 and 1 of call 0 are the value's and gradient's; call 1's value is draw 2,
    // whether or not the calls asked for the metric.
    let backend = StateVectorBackend::default();
    let (c, h) = problem();
    let options = EstimateOptions::default();
    let mut rng = SeededRng::new(8);
    let draws: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
    let bound = c.bind(&X).unwrap();
    let want = |seed| {
        estimate_with_options(&backend, &bound, &h, 200, seed, options)
            .unwrap()
            .value
    };
    let mut cost = shot_cost(&backend, &c, &h, 200, options, 8);
    let first = cost(&X, &Request::value().metric(true)).unwrap();
    let second = cost(&X, &Request::value().metric(true)).unwrap();
    assert_eq!(first.value.to_bits(), want(draws[0]).to_bits());
    assert_eq!(second.value.to_bits(), want(draws[2]).to_bits());
}

/// A cost that records every request and returns the exact value, gradient and metric.
fn recording<'a>(
    c: &'a Circuit,
    h: &'a Observable,
    log: &'a RefCell<Vec<Request>>,
    shots_per_call: Option<u64>,
) -> impl FnMut(&[f64], &Request) -> Result<Evaluation, Infallible> + 'a {
    move |x, request| {
        log.borrow_mut().push(request.clone());
        let e = qcore_rt::metric_evaluation(c, h, x).unwrap();
        Ok(match shots_per_call {
            Some(s) => e.with_shots(s),
            None => e,
        })
    }
}

#[test]
fn qng_puts_its_options_into_iterate_requests_only() {
    let (c, h) = problem();
    let log = RefCell::new(Vec::new());
    let qng = Qng {
        metric: MetricApprox::BlockDiagonal,
        value_shots: Some(11),
        gradient_shots: Some(22),
        metric_shots: Some(33),
        backtracking: true,
        learning_rate: 0.05,
        max_iterations: 4,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    qng.minimize_requested(&mut recording(&c, &h, &log, Some(1)), &X)
        .unwrap();
    let log = log.borrow();
    assert!(log.len() >= 5);
    for request in log.iter() {
        assert_eq!(request.value_shots, Some(11));
        if request.metric {
            assert!(request.gradient);
            assert_eq!(request.metric_approx, MetricApprox::BlockDiagonal);
            assert_eq!(request.metric_shots, Some(33));
            assert_eq!(request.gradient_shots, Some(vec![22; 4]));
        } else {
            // A line-search trial asks for its value only.
            assert!(!request.gradient);
        }
    }
    assert!(log.iter().any(|r| r.metric));
}

#[test]
fn the_shot_budget_stops_on_reported_shots() {
    let (c, h) = problem();
    let log = RefCell::new(Vec::new());
    // Every call reports 100 shots, no backtracking: the first evaluation spends 100 and
    // each iteration one call of 100, so a budget of 450 allows four iterations.
    let qng = Qng {
        shot_budget: Some(450),
        learning_rate: 0.05,
        max_iterations: 1000,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let r = qng
        .minimize_requested(&mut recording(&c, &h, &log, Some(100)), &X)
        .unwrap();
    assert_eq!(r.reason, StopReason::ShotBudget);
    assert_eq!(r.iterations, 3);
    assert_eq!(r.shots, Some(400));
    assert_eq!(r.history.last().unwrap().shots, Some(400));
    assert_eq!(r.evaluations, 4);

    // A budget the first evaluation already passes stops before the first step.
    let r = Qng {
        shot_budget: Some(50),
        ..qng.clone()
    }
    .minimize_requested(&mut recording(&c, &h, &log, Some(100)), &X)
    .unwrap();
    assert_eq!((r.reason, r.iterations), (StopReason::ShotBudget, 0));
}

#[test]
fn a_budget_on_a_cost_without_shots_is_an_error() {
    let (c, h) = problem();
    let log = RefCell::new(Vec::new());
    let qng = Qng {
        shot_budget: Some(1000),
        ..Qng::default()
    };
    let r = qng.minimize_requested(&mut recording(&c, &h, &log, None), &X);
    assert!(matches!(r, Err(OptimizeError::ShotsRequired)));
}

/// `f(x) = ½‖x‖²` with a fixed indefinite metric.
fn indefinite_cost(metric: Vec<f64>) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x: &[f64]| {
        let value = 0.5 * x.iter().map(|v| v * v).sum::<f64>();
        Ok(Evaluation::with_metric(value, x.to_vec(), metric.clone()))
    }
}

#[test]
fn an_indefinite_metric_needs_absolute_metric() {
    let g = vec![1.0, 2.0, 2.0, 1.0]; // eigenvalues 3 and −1
    let plain = Qng {
        max_iterations: 1,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let r = plain.minimize(&mut indefinite_cost(g.clone()), &[1.0, 0.5]);
    assert!(matches!(r, Err(OptimizeError::NotPositiveDefinite { .. })));

    let (eta, eps) = (0.5, 0.25);
    let absolute = Qng {
        absolute_metric: true,
        learning_rate: eta,
        regularization: eps,
        max_iterations: 1,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let start = [1.0, 0.5];
    let r = absolute.minimize(&mut indefinite_cost(g), &start).unwrap();
    // |g| = [[2, 1], [1, 2]]; solve (|g| + εI) d = ∇f = start by Cramer's rule.
    let (a, b) = (2.0 + eps, 1.0);
    let det = a * a - b * b;
    let d = [
        (a * start[0] - b * start[1]) / det,
        (a * start[1] - b * start[0]) / det,
    ];
    for i in 0..2 {
        let want = start[i] - eta * d[i];
        assert!(
            (r.x[i] - want).abs() < 1e-12,
            "x[{i}]: {} vs {want}",
            r.x[i]
        );
    }
}

#[test]
fn a_zero_eigenvalue_without_regularization_is_not_positive_definite() {
    let g = vec![1.0, 1.0, 1.0, 1.0]; // eigenvalues 2 and 0
    let qng = Qng {
        absolute_metric: true,
        regularization: 0.0,
        max_iterations: 1,
        ..Qng::default()
    };
    let r = qng.minimize(&mut indefinite_cost(g), &[1.0, 0.5]);
    assert!(matches!(r, Err(OptimizeError::NotPositiveDefinite { .. })));
}

#[test]
fn defaults_leave_exact_runs_unchanged() {
    let (c, h) = problem();
    let log = RefCell::new(Vec::new());
    let qng = Qng {
        max_iterations: 10,
        gradient_tolerance: 0.0,
        ..Qng::default()
    };
    let requested = qng
        .minimize_requested(&mut recording(&c, &h, &log, None), &X)
        .unwrap();
    let plain = qng
        .minimize(&mut |p: &[f64]| qcore_rt::metric_evaluation(&c, &h, p), &X)
        .unwrap();
    assert_eq!(requested, plain);
    let log = log.borrow();
    assert!(log
        .iter()
        .all(|r| *r == Request::with_gradient().metric(true)));
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn qng_from_shots_reaches_the_ground_energy() {
    let (c, h) = problem();
    let backend = StateVectorBackend::default();
    let ground = -(2.0f64).sqrt();
    for approx in [MetricApprox::Full, MetricApprox::BlockDiagonal] {
        let mut gaps = Vec::new();
        let mut totals = Vec::new();
        for seed in 0..11u64 {
            let mut cost = shot_cost(&backend, &c, &h, 1000, EstimateOptions::default(), seed);
            let qng = Qng {
                metric: approx,
                absolute_metric: true,
                regularization: 1e-2,
                learning_rate: 0.1,
                max_iterations: 60,
                gradient_tolerance: 0.0,
                ..Qng::default()
            };
            let r = qng.minimize_requested(&mut cost, &X).unwrap();
            let energy = expectation(&c.bind(&r.x).unwrap(), &h).unwrap();
            gaps.push((energy - ground).abs());
            totals.push(r.shots.unwrap() as f64);
        }
        let gap = median(gaps);
        assert!(gap < 1e-2, "{approx:?}: median gap {gap}");
        eprintln!("{approx:?}: median shots {}", median(totals));
    }
}
