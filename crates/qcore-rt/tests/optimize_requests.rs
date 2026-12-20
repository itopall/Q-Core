//! Cost requests and shot accounting (`docs/shot-aware-optimization.md` D1–D3).

use qcore_rt::optimize::{
    Adam, Bounds, Evaluation, GradientDescent, Lbfgs, LbfgsB, LineSearch, NelderMead, Newton,
    NewtonCg, OptimizeError, OptimizeResult, Optimizer, Qng, Request, Spsa, TrustNcg,
};
use std::convert::Infallible;

/// Rosenbrock's function with its gradient and Hessian (row-major).
fn rosenbrock(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let (a, b) = (x[0], x[1]);
    let value = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
    let gradient = vec![
        -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
        200.0 * (b - a * a),
    ];
    let hessian = vec![
        2.0 - 400.0 * b + 1200.0 * a * a,
        -400.0 * a,
        -400.0 * a,
        200.0,
    ];
    (value, gradient, hessian)
}

const START: [f64; 2] = [-1.2, 1.0];
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

/// Which parts a request-ignoring cost returns on every call.
#[derive(Clone, Copy)]
enum Parts {
    Value,
    Gradient,
    Metric,
    Hessian,
}

/// One call the optimizer made.
#[derive(Clone, Debug)]
struct Call {
    x: Vec<f64>,
    request: Request,
}

/// Runs `optimizer` through `minimize_requested`, recording every call. A request-aware
/// cost returns exactly the requested parts (the metric is the identity); otherwise the
/// cost returns `parts` whatever it is asked.
fn run<O: Optimizer>(optimizer: &O, parts: Parts, aware: bool) -> (OptimizeResult, Vec<Call>) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64], request: &Request| -> Result<Evaluation, Infallible> {
        calls.push(Call {
            x: x.to_vec(),
            request: request.clone(),
        });
        let (value, gradient, hessian) = rosenbrock(x);
        let mut e = Evaluation::value_only(value);
        let (g, m, h) = if aware {
            (request.gradient, request.metric, request.hessian)
        } else {
            match parts {
                Parts::Value => (false, false, false),
                Parts::Gradient => (true, false, false),
                Parts::Metric => (true, true, false),
                Parts::Hessian => (true, false, true),
            }
        };
        if g {
            e.gradient = Some(gradient);
        }
        if m {
            e.metric = Some(IDENTITY.to_vec());
        }
        if h {
            e.hessian = Some(hessian);
        }
        Ok(e)
    };
    let result = optimizer.minimize_requested(&mut cost, &START).unwrap();
    (result, calls)
}

/// The same run through the request-ignoring `minimize`.
fn run_plain<O: Optimizer>(optimizer: &O, parts: Parts) -> OptimizeResult {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let (value, gradient, hessian) = rosenbrock(x);
        Ok(match parts {
            Parts::Value => Evaluation::value_only(value),
            Parts::Gradient => Evaluation::with_gradient(value, gradient),
            Parts::Metric => Evaluation::with_metric(value, gradient, IDENTITY.to_vec()),
            Parts::Hessian => Evaluation::with_hessian(value, gradient, hessian),
        })
    };
    optimizer.minimize(&mut cost, &START).unwrap()
}

fn qng_backtracking() -> Qng {
    Qng {
        learning_rate: 1.0,
        backtracking: true,
        max_iterations: 200,
        ..Qng::default()
    }
}

fn lbfgs_wolfe() -> Lbfgs {
    Lbfgs {
        line_search: LineSearch::StrongWolfe,
        ..Lbfgs::default()
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|a| a.to_bits()).collect()
}

/// `x`, `value`, `iterations`, `reason` and the history's values and gradient norms,
/// bitwise.
fn same_path(a: &OptimizeResult, b: &OptimizeResult) -> bool {
    bits(&a.x) == bits(&b.x)
        && a.value.to_bits() == b.value.to_bits()
        && a.iterations == b.iterations
        && a.reason == b.reason
        && a.history.len() == b.history.len()
        && a.history.iter().zip(&b.history).all(|(s, t)| {
            s.value.to_bits() == t.value.to_bits()
                && s.gradient_norm.map(f64::to_bits) == t.gradient_norm.map(f64::to_bits)
        })
}

#[test]
fn request_ignoring_costs_give_the_plain_run_without_follow_up_calls() {
    fn check<O: Optimizer>(name: &str, optimizer: &O, parts: Parts) {
        let (result, calls) = run(optimizer, parts, false);
        let plain = run_plain(optimizer, parts);
        assert!(same_path(&result, &plain), "{name}: path differs");
        assert_eq!(result.evaluations, plain.evaluations, "{name}");
        assert_eq!(result.history, plain.history, "{name}");
        assert_eq!(calls.len(), result.evaluations, "{name}");
        for pair in calls.windows(2) {
            assert_ne!(
                bits(&pair[0].x),
                bits(&pair[1].x),
                "{name}: a follow-up call"
            );
        }
    }
    check("qng", &qng_backtracking(), Parts::Metric);
    check("newton", &Newton::default(), Parts::Hessian);
    check("trust_ncg", &TrustNcg::default(), Parts::Hessian);
    check("newton_cg", &NewtonCg::default(), Parts::Hessian);
    check("lbfgs", &Lbfgs::default(), Parts::Gradient);
    check("lbfgs_wolfe", &lbfgs_wolfe(), Parts::Gradient);
}

/// Checks a request-aware run whose trials request `trial` and whose iterates request
/// `iterate`: every call is an iterate request, a trial request, or a follow-up at the
/// previous trial's point requesting exactly `follow_up`. Returns the number of
/// trials that got no follow-up (rejected ones).
fn check_trials(
    name: &str,
    calls: &[Call],
    iterate: &Request,
    trial: &Request,
    follow_up: &Request,
) -> usize {
    assert_eq!(
        &calls[0].request, iterate,
        "{name}: the start is an iterate"
    );
    let mut rejected = 0;
    for (i, call) in calls.iter().enumerate().skip(1) {
        if &call.request == trial {
            let followed = calls
                .get(i + 1)
                .is_some_and(|next| &next.request == follow_up && bits(&next.x) == bits(&call.x));
            if !followed {
                rejected += 1;
            }
        } else if &call.request == follow_up {
            assert_eq!(
                &calls[i - 1].request,
                trial,
                "{name}: follow-up after a trial"
            );
            assert_eq!(
                bits(&calls[i - 1].x),
                bits(&call.x),
                "{name}: at the trial's point"
            );
        } else {
            assert_eq!(&call.request, iterate, "{name}: call {i}");
        }
    }
    rejected
}

#[test]
fn line_search_and_trust_region_trials_request_what_they_read() {
    let full_metric = Request::with_gradient().metric(true);
    let full_hessian = Request::with_gradient().hessian(true);

    let (_, calls) = run(&qng_backtracking(), Parts::Metric, true);
    let rejected = check_trials(
        "qng",
        &calls,
        &full_metric,
        &Request::value(),
        &Request::with_gradient().metric(true),
    );
    assert!(rejected > 0, "qng: the run must reject some trials");

    let (_, calls) = run(&Newton::default(), Parts::Hessian, true);
    check_trials(
        "newton",
        &calls,
        &full_hessian,
        &Request::value(),
        &full_hessian,
    );

    let (_, calls) = run(&TrustNcg::default(), Parts::Hessian, true);
    check_trials(
        "trust_ncg",
        &calls,
        &full_hessian,
        &Request::value(),
        &full_hessian,
    );

    let (_, calls) = run(&Lbfgs::default(), Parts::Gradient, true);
    check_trials(
        "lbfgs",
        &calls,
        &Request::with_gradient(),
        &Request::value(),
        &Request::with_gradient(),
    );

    // Newton-CG's Wolfe trials read the gradient; only the Hessian is fetched later.
    let (_, calls) = run(&NewtonCg::default(), Parts::Hessian, true);
    check_trials(
        "newton_cg",
        &calls,
        &full_hessian,
        &Request::with_gradient(),
        &Request::value().hessian(true),
    );
}

#[test]
fn methods_without_trials_request_the_same_parts_on_every_call() {
    fn all<O: Optimizer>(name: &str, optimizer: &O, parts: Parts, expected: &Request) {
        let (_, calls) = run(optimizer, parts, true);
        assert!(calls.iter().all(|c| &c.request == expected), "{name}");
    }
    let gradient = Request::with_gradient();
    let gd = GradientDescent {
        learning_rate: 1e-3,
        max_iterations: 50,
        ..GradientDescent::default()
    };
    all("gd", &gd, Parts::Gradient, &gradient);
    let adam = Adam {
        max_iterations: 50,
        ..Adam::default()
    };
    all("adam", &adam, Parts::Gradient, &gradient);
    all("lbfgs_wolfe", &lbfgs_wolfe(), Parts::Gradient, &gradient);
    let bounds = Bounds::new(&[(Some(-1.5), Some(0.8)), (None, Some(2.0))]).unwrap();
    let lbfgsb = LbfgsB {
        bounds: Some(bounds),
        ..LbfgsB::default()
    };
    all("lbfgsb", &lbfgsb, Parts::Gradient, &gradient);
    let spsa = Spsa {
        max_iterations: 20,
        ..Spsa::default()
    };
    all("spsa", &spsa, Parts::Value, &Request::value());
    all(
        "nelder_mead",
        &NelderMead::default(),
        Parts::Value,
        &Request::value(),
    );
}

#[test]
fn request_aware_costs_follow_the_same_path_and_skip_unread_parts() {
    fn check<O: Optimizer>(name: &str, optimizer: &O, parts: Parts) -> Vec<Call> {
        let (aware, calls) = run(optimizer, parts, true);
        let plain = run_plain(optimizer, parts);
        assert!(same_path(&aware, &plain), "{name}: path differs");
        assert!(aware.evaluations >= plain.evaluations, "{name}");
        calls
    }
    check("qng", &qng_backtracking(), Parts::Metric);
    check("trust_ncg", &TrustNcg::default(), Parts::Hessian);
    check("newton_cg", &NewtonCg::default(), Parts::Hessian);
    check("lbfgs", &Lbfgs::default(), Parts::Gradient);
    let calls = check("newton", &Newton::default(), Parts::Hessian);
    // Hessians only at iterates: one per history entry.
    let plain = run_plain(&Newton::default(), Parts::Hessian);
    let hessians = calls.iter().filter(|c| c.request.hessian).count();
    assert_eq!(hessians, plain.history.len());
}

/// A cost that reports `shots(call index)` shots per call.
fn run_with_shots<O: Optimizer>(
    optimizer: &O,
    parts: Parts,
    shots: impl Fn(usize) -> Option<u64>,
) -> OptimizeResult {
    let mut index = 0;
    let mut cost = |x: &[f64], _: &Request| -> Result<Evaluation, Infallible> {
        let (value, gradient, hessian) = rosenbrock(x);
        let e = match parts {
            Parts::Value => Evaluation::value_only(value),
            Parts::Gradient | Parts::Metric => Evaluation::with_gradient(value, gradient),
            Parts::Hessian => Evaluation::with_hessian(value, gradient, hessian),
        };
        let s = shots(index);
        index += 1;
        Ok(match s {
            Some(s) => e.with_shots(s),
            None => e,
        })
    };
    optimizer.minimize_requested(&mut cost, &START).unwrap()
}

#[test]
fn reported_shots_are_summed_over_every_call() {
    let newton = Newton::default();
    let result = run_with_shots(&newton, Parts::Hessian, |i| Some(7 + i as u64));
    let n = result.evaluations as u64;
    assert_eq!(result.shots, Some(7 * n + n * (n - 1) / 2));
    assert_eq!(result.history[0].shots, Some(7));
    let steps: Vec<u64> = result.history.iter().map(|s| s.shots.unwrap()).collect();
    assert!(steps.windows(2).all(|w| w[0] <= w[1]));
    assert!(*steps.last().unwrap() <= result.shots.unwrap());

    // With follow-up calls: a request-aware Newton run's shots count them too.
    let mut calls = 0;
    let mut cost = |x: &[f64], r: &Request| -> Result<Evaluation, Infallible> {
        calls += 1;
        let (value, gradient, hessian) = rosenbrock(x);
        let mut e = Evaluation::value_only(value).with_shots(3);
        if r.gradient {
            e.gradient = Some(gradient);
        }
        if r.hessian {
            e.hessian = Some(hessian);
        }
        Ok(e)
    };
    let result = newton.minimize_requested(&mut cost, &START).unwrap();
    assert_eq!(result.evaluations, calls);
    assert_eq!(result.shots, Some(3 * calls as u64));

    let spsa = Spsa {
        max_iterations: 10,
        ..Spsa::default()
    };
    let result = run_with_shots(&spsa, Parts::Value, |_| Some(100));
    assert_eq!(result.shots, Some(100 * result.evaluations as u64));
}

#[test]
fn shots_are_none_once_one_call_reports_none() {
    let result = run_with_shots(&lbfgs_wolfe(), Parts::Gradient, |i| {
        if i == 2 {
            None
        } else {
            Some(10)
        }
    });
    assert!(result.evaluations > 3);
    assert_eq!(result.shots, None);
    assert_eq!(result.history[0].shots, Some(10));
    assert_eq!(result.history.last().unwrap().shots, None);

    // A cost that reports nothing: `None` throughout, as for every existing cost.
    let plain = run_plain(&lbfgs_wolfe(), Parts::Gradient);
    assert_eq!(plain.shots, None);
    assert!(plain.history.iter().all(|s| s.shots.is_none()));
}

#[test]
fn a_value_only_cost_still_fails_at_the_start() {
    let mut calls = 0;
    let mut cost = |x: &[f64], _: &Request| -> Result<Evaluation, Infallible> {
        calls += 1;
        Ok(Evaluation::value_only(rosenbrock(x).0))
    };
    let error = Lbfgs::default()
        .minimize_requested(&mut cost, &START)
        .unwrap_err();
    assert!(matches!(error, OptimizeError::GradientRequired));
    assert_eq!(calls, 1);
}

#[test]
fn request_and_evaluation_builders() {
    let r = Request::value()
        .gradient(true)
        .metric(true)
        .hessian(false)
        .with_value_shots(Some(100))
        .with_gradient_shots(Some(vec![4, 8]));
    assert!(r.gradient && r.metric && !r.hessian);
    assert_eq!(r.value_shots, Some(100));
    assert_eq!(r.gradient_shots, Some(vec![4, 8]));
    assert_eq!(Request::value(), Request::default());
    assert_eq!(Request::with_gradient(), Request::value().gradient(true));

    let e = Evaluation::with_gradient(1.0, vec![2.0])
        .with_shots(50)
        .with_std_errors(Some(0.1), Some(vec![0.2]));
    assert_eq!(e.shots, Some(50));
    assert_eq!(e.value_std_error, Some(0.1));
    assert_eq!(e.gradient_std_errors, Some(vec![0.2]));
    let plain = Evaluation::with_hessian(1.0, vec![2.0], vec![3.0]);
    assert_eq!(
        (
            plain.shots,
            plain.value_std_error,
            plain.gradient_std_errors
        ),
        (None, None, None)
    );
}

#[test]
fn new_variants_display() {
    let e: OptimizeError<Infallible> = OptimizeError::StdErrorRequired;
    assert_eq!(
        e.to_string(),
        "this optimizer needs the gradient's standard errors"
    );
    let e: OptimizeError<Infallible> = OptimizeError::FidelityRequired;
    assert_eq!(e.to_string(), "this optimizer needs a fidelity");
}
