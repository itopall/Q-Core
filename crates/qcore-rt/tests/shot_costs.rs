//! Term sampling, per-component parameter shift, fidelity and request-aware costs
//! (`docs/shot-aware-optimization.md` D4).

use qcore_ir::{Angle, Circuit, IrError, Observable};
use qcore_rt::optimize::{GradientDescent, Newton, Optimizer, Request};
use qcore_rt::{
    estimate_with_options, exact_cost, expectation, fidelity, fidelity_shots, gradient, hessian,
    metric_tensor, parameter_shift, parameter_shift_per_component, shot_cost, Allocation,
    EstimateError, EstimateOptions,
};
use qcore_sim::{SimError, StateVectorBackend};

fn sampled() -> EstimateOptions {
    EstimateOptions {
        allocation: Allocation::Sampled,
        ..EstimateOptions::default()
    }
}

/// A two-qubit entangled state with real amplitudes.
fn state() -> Circuit {
    let mut c = Circuit::new(2, 0);
    c.ry(0.7, 0).unwrap().ry(-0.4, 1).unwrap().cx(0, 1).unwrap();
    c
}

/// Negative coefficients, an identity term and terms that do not commute qubit-wise.
fn observable() -> Observable {
    Observable::from_labels(&[("ZZ", 0.5), ("IX", -0.8), ("ZI", 0.3), ("II", 0.2)]).unwrap()
}

/// `M = Σ|c_k|` over the non-identity terms, and the identity coefficient.
const M: f64 = 0.5 + 0.8 + 0.3;
const C_I: f64 = 0.2;

#[test]
fn term_sampling_is_unbiased_with_the_analytic_variance() {
    let backend = StateVectorBackend::default();
    let (c, o) = (state(), observable());
    let exact = expectation(&c, &o).unwrap();
    let per_shot = M * M - (exact - C_I).powi(2);
    let (seeds, shots) = (200u64, 400usize);
    let estimates: Vec<f64> = (0..seeds)
        .map(|seed| {
            let e = estimate_with_options(&backend, &c, &o, shots, seed, sampled()).unwrap();
            assert_eq!(e.group_shots.iter().sum::<usize>(), shots);
            assert!(e.groups <= 3);
            e.value
        })
        .collect();
    let n = seeds as f64;
    let mean = estimates.iter().sum::<f64>() / n;
    let sigma_of_mean = (per_shot / (shots as f64 * n)).sqrt();
    assert!(
        (mean - exact).abs() < 4.0 * sigma_of_mean,
        "mean {mean} vs exact {exact}, sigma {sigma_of_mean}"
    );
    // The spread across seeds matches the analytic per-shot variance.
    let spread = estimates.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let ratio = spread * shots as f64 / per_shot;
    assert!((0.75..1.33).contains(&ratio), "spread ratio {ratio}");
}

#[test]
fn reported_error_follows_the_per_shot_variance() {
    let backend = StateVectorBackend::default();
    let (c, o) = (state(), observable());
    let exact = expectation(&c, &o).unwrap();
    let per_shot = M * M - (exact - C_I).powi(2);
    let e = estimate_with_options(&backend, &c, &o, 20_000, 7, sampled()).unwrap();
    let reported = e.std_error.powi(2) * 20_000.0;
    assert!(
        (reported / per_shot - 1.0).abs() < 0.05,
        "{reported} vs {per_shot}"
    );
}

#[test]
fn term_counts_follow_the_weights() {
    let backend = StateVectorBackend::default();
    let shots = 30_000;
    let e = estimate_with_options(&backend, &state(), &observable(), shots, 11, sampled()).unwrap();
    assert_eq!(e.groups, 3);
    let weights = [0.5, 0.8, 0.3];
    let chi2: f64 = e
        .group_shots
        .iter()
        .zip(weights)
        .map(|(&n, w)| {
            let expected = shots as f64 * w / M;
            (n as f64 - expected).powi(2) / expected
        })
        .sum();
    // Two degrees of freedom: the 99.9 % quantile is 13.8.
    assert!(chi2 < 13.8, "chi2 {chi2}, counts {:?}", e.group_shots);
}

#[test]
fn term_sampling_is_reproducible_and_checks_its_input() {
    let backend = StateVectorBackend::default();
    let (c, o) = (state(), observable());
    let a = estimate_with_options(&backend, &c, &o, 300, 5, sampled()).unwrap();
    let b = estimate_with_options(&backend, &c, &o, 300, 5, sampled()).unwrap();
    assert_eq!(a, b);
    let other = estimate_with_options(&backend, &c, &o, 300, 6, sampled()).unwrap();
    assert_ne!(a.value.to_bits(), other.value.to_bits());

    let identity = Observable::from_labels(&[("II", 1.5)]).unwrap();
    let e = estimate_with_options(&backend, &c, &identity, 10, 1, sampled()).unwrap();
    assert_eq!((e.value, e.std_error, e.groups), (1.5, 0.0, 0));
    assert!(matches!(
        estimate_with_options(&backend, &c, &o, 1, 1, sampled()),
        Err(EstimateError::TooFewShots {
            shots: 1,
            groups: 3
        })
    ));
}

/// A circuit with three parameters, one used twice.
fn ansatz() -> Circuit {
    let mut c = Circuit::new(2, 0);
    c.ry(Angle::param(0), 0).unwrap();
    c.ry(Angle::param(1), 1).unwrap();
    c.cx(0, 1).unwrap();
    c.rz(Angle::param(2), 1).unwrap();
    c.ry(
        Angle::Param {
            index: 0,
            coeff: 0.5,
        },
        1,
    )
    .unwrap();
    c
}

const X: [f64; 3] = [0.3, -0.9, 1.4];

#[test]
fn per_component_shift_with_equal_shots_is_the_plain_shift() {
    let backend = StateVectorBackend::default();
    let (c, o) = (ansatz(), observable());
    for options in [EstimateOptions::default(), sampled()] {
        let plain = parameter_shift(&backend, &c, &o, &X, 250, 3, options).unwrap();
        let each =
            parameter_shift_per_component(&backend, &c, &o, &X, &[250; 3], 3, options).unwrap();
        assert_eq!(plain, each);
    }
    // More shots on one component shrink its standard error only.
    let base = parameter_shift_per_component(
        &backend,
        &c,
        &o,
        &X,
        &[200, 200, 200],
        3,
        EstimateOptions::default(),
    )
    .unwrap();
    let more = parameter_shift_per_component(
        &backend,
        &c,
        &o,
        &X,
        &[200, 20_000, 200],
        3,
        EstimateOptions::default(),
    )
    .unwrap();
    assert!(more.std_errors[1] < 0.2 * base.std_errors[1]);
    assert!(matches!(
        parameter_shift_per_component(&backend, &c, &o, &X, &[200; 2], 3, Default::default()),
        Err(EstimateError::Sim(SimError::InvalidParameters(
            IrError::ParamCountMismatch {
                expected: 3,
                got: 2
            }
        )))
    ));
}

#[test]
fn fidelity_matches_the_analytic_overlap() {
    let mut c = Circuit::new(2, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .ry(Angle::param(1), 1)
        .unwrap();
    let (x, y) = ([0.4, -1.2], [1.1, 0.5]);
    let expected =
        ((x[0] - y[0]) / 2.0_f64).cos().powi(2) * ((x[1] - y[1]) / 2.0_f64).cos().powi(2);
    assert!((fidelity(&c, &x, &y).unwrap() - expected).abs() < 1e-12);
    assert!((fidelity(&ansatz(), &X, &X).unwrap() - 1.0).abs() < 1e-12);

    let backend = StateVectorBackend::default();
    let e = fidelity_shots(&backend, &c, &x, &y, 4000, 9).unwrap();
    assert!(
        (e.value - expected).abs() < 4.0 * e.std_error,
        "{e:?} vs {expected}"
    );
    assert_eq!(e, fidelity_shots(&backend, &c, &x, &y, 4000, 9).unwrap());
    let same = fidelity_shots(&backend, &ansatz(), &X, &X, 500, 1).unwrap();
    assert_eq!((same.value, same.std_error), (1.0, 0.0));
    assert!(matches!(
        fidelity_shots(&backend, &c, &x, &y, 1, 9),
        Err(EstimateError::TooFewShots {
            shots: 1,
            groups: 1
        })
    ));
    let mut measured = Circuit::new(1, 1);
    measured.h(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(
        fidelity(&measured, &[], &[]).unwrap_err(),
        SimError::NonUnitaryCircuit
    );
}

#[test]
fn exact_cost_computes_only_what_is_requested() {
    let (c, o) = (ansatz(), observable());
    let mut cost = exact_cost(&c, &o);
    let value = expectation(&c.bind(&X).unwrap(), &o).unwrap();

    let e = cost(&X, &Request::value()).unwrap();
    assert_eq!(e.value.to_bits(), value.to_bits());
    assert_eq!((e.gradient, e.metric, e.hessian), (None, None, None));

    let full = Request::with_gradient().metric(true).hessian(true);
    let e = cost(&X, &full).unwrap();
    assert_eq!(e.value.to_bits(), value.to_bits());
    assert_eq!(e.gradient, Some(gradient(&c, &o, &X).unwrap().gradient));
    assert_eq!(e.metric, Some(metric_tensor(&c, &X).unwrap()));
    assert_eq!(e.hessian, Some(hessian(&c, &o, &X).unwrap().hessian));
    assert_eq!(e.shots, None);
}

#[test]
fn newton_on_exact_cost_follows_the_full_run_with_hessians_only_at_iterates() {
    let (c, o) = (ansatz(), observable());
    let start = [0.5, 0.5, 0.5];
    let newton = Newton::default();

    let mut aware = exact_cost(&c, &o);
    let mut hessians = 0;
    let mut counting = |x: &[f64], r: &Request| {
        hessians += usize::from(r.hessian);
        aware(x, r)
    };
    let a = newton.minimize_requested(&mut counting, &start).unwrap();

    let mut inner = exact_cost(&c, &o);
    let full = Request::with_gradient().hessian(true);
    let mut ignoring = |x: &[f64]| inner(x, &full);
    let b = newton.minimize(&mut ignoring, &start).unwrap();

    assert_eq!(a.x, b.x);
    assert_eq!(a.value.to_bits(), b.value.to_bits());
    assert_eq!(a.history.len(), b.history.len());
    assert_eq!(hessians, b.history.len());
}

#[test]
fn shot_cost_reports_its_shots_and_errors() {
    let backend = StateVectorBackend::default();
    let (c, o) = (ansatz(), observable());
    // Two qubit-wise groups (ZZ with ZI, and IX); each estimate runs `shots` per group.
    let groups = 2u64;
    let mut cost = shot_cost(&backend, &c, &o, 100, EstimateOptions::default(), 4);
    let request = Request::with_gradient()
        .with_value_shots(Some(300))
        .with_gradient_shots(Some(vec![10, 20, 30]));
    let e = cost(&X, &request).unwrap();
    // Parameter 0 occurs twice, 1 and 2 once; two shifted estimates per occurrence.
    let gradient_shots = 2 * (2 * 10 + 20 + 30) * groups;
    assert_eq!(e.shots, Some(300 * groups + gradient_shots));
    assert!(e.value_std_error.unwrap() > 0.0);
    assert_eq!(e.gradient.as_ref().unwrap().len(), 3);
    assert_eq!(e.gradient_std_errors.as_ref().unwrap().len(), 3);

    let e = cost(&X, &Request::value()).unwrap();
    assert_eq!(e.shots, Some(100 * groups));
    assert_eq!(e.gradient, None);
    assert_eq!(e.gradient_std_errors, None);

    assert!(matches!(
        cost(&X, &Request::value().hessian(true)),
        Err(EstimateError::UnsupportedRequest)
    ));
    assert!(matches!(
        cost(
            &X,
            &Request::with_gradient().with_gradient_shots(Some(vec![5]))
        ),
        Err(EstimateError::Sim(SimError::InvalidParameters(_)))
    ));
}

#[test]
fn shot_cost_seeds_do_not_depend_on_earlier_requests() {
    let backend = StateVectorBackend::default();
    let (c, o) = (ansatz(), observable());
    let options = EstimateOptions::default();
    let mut a = shot_cost(&backend, &c, &o, 200, options, 8);
    let mut b = shot_cost(&backend, &c, &o, 200, options, 8);
    let first_a = a(&X, &Request::value()).unwrap();
    let first_b = b(&X, &Request::with_gradient()).unwrap();
    assert_eq!(first_a.value.to_bits(), first_b.value.to_bits());
    let second_a = a(&X, &Request::value()).unwrap();
    let second_b = b(&X, &Request::value()).unwrap();
    assert_eq!(second_a, second_b);

    // Rosalin's estimator through the same cost.
    let mut rosalin = shot_cost(&backend, &c, &o, 2000, sampled(), 8);
    let e = rosalin(&X, &Request::value()).unwrap();
    let exact = expectation(&c.bind(&X).unwrap(), &o).unwrap();
    assert!((e.value - exact).abs() < 4.0 * e.value_std_error.unwrap());
    assert_eq!(e.shots, Some(2000));
}

#[test]
fn shot_cost_drives_an_optimizer_through_requests() {
    let backend = StateVectorBackend::default();
    let (c, o) = (ansatz(), observable());
    let mut cost = shot_cost(&backend, &c, &o, 50, EstimateOptions::default(), 2);
    let gd = GradientDescent {
        learning_rate: 0.1,
        max_iterations: 5,
        ..Default::default()
    };
    let result = gd.minimize_requested(&mut cost, &X).unwrap();
    assert_eq!(result.evaluations, 6);
    assert!(result.shots.unwrap() > 0);
}

#[test]
fn owned_shot_cost_matches_the_closure_call_for_call() {
    let backend = StateVectorBackend::default();
    let (c, o) = (ansatz(), observable());
    for options in [EstimateOptions::default(), sampled()] {
        let mut lent = shot_cost(&backend, &c, &o, 150, options, 12);
        let mut owned =
            qcore_rt::ShotCost::new(backend.clone(), c.clone(), o.clone(), 150, options, 12);
        let requests = [
            Request::value(),
            Request::with_gradient().with_gradient_shots(Some(vec![10, 30, 50])),
            Request::with_gradient().with_value_shots(Some(400)),
        ];
        for request in &requests {
            assert_eq!(
                lent(&X, request).unwrap(),
                owned.evaluate(&X, request).unwrap()
            );
        }
        assert!(matches!(
            owned.evaluate(&X, &Request::value().hessian(true)),
            Err(EstimateError::UnsupportedRequest)
        ));
    }
}
