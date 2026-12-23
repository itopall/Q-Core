//! COBYLA (M29, `docs/cobyla-constraints.md` D1–D5): the evaluated points, the final
//! point, the evaluation count and the status against SciPy 1.15.3's
//! `minimize(method="COBYLA")` (`fixtures/scipy/cobyla.json` from
//! `tools/gen_scipy_fixtures.py`), plus the analytic, feasibility, accounting and error
//! tests of the design.

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Bounds, Cobyla, Constraints, Evaluation, OptimizeError, OptimizeResult, Optimizer, Request,
    StopReason,
};
use serde_json::Value;
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Every evaluated point against SciPy's (D5).
const POINT_TOLERANCE: f64 = 1e-10;
/// The final point and its violation against SciPy's (D5).
const FINAL_TOLERANCE: f64 = 1e-8;
/// SciPy's `catol` and the default `feasibility_tolerance`.
const FEASIBILITY: f64 = 2e-4;

type Function = fn(&[f64]) -> f64;

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(num).collect()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|a| a.to_bits()).collect()
}

// The generator's costs and constraints, in its order of operations.

fn quadratic2(x: &[f64]) -> f64 {
    let a = x[0] - 1.0;
    let b = x[1] + 2.0;
    a * a + 4.0 * (b * b) + x[0] * x[1]
}

fn coupled_quadratic4(x: &[f64]) -> f64 {
    let mut value = 0.0;
    for (i, xi) in x.iter().enumerate() {
        let weight = i as f64 + 1.0;
        let d = xi - 0.5 * weight;
        value += weight * (d * d);
    }
    value + 0.5 * x[0] * x[3]
}

fn rosenbrock2(x: &[f64]) -> f64 {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    100.0 * (a * a) + b * b
}

fn distance2(x: &[f64]) -> f64 {
    let a = x[0] - 2.0;
    let b = x[1] - 1.0;
    a * a + b * b
}

fn product2(x: &[f64]) -> f64 {
    x[0] * x[1]
}

fn half_plane(x: &[f64]) -> f64 {
    1.0 - x[0] - x[1]
}

fn unit_disc(x: &[f64]) -> f64 {
    1.0 - (x[0] * x[0] + x[1] * x[1])
}

fn disc_1_5(x: &[f64]) -> f64 {
    1.5 - (x[0] * x[0] + x[1] * x[1])
}

fn upper_half(x: &[f64]) -> f64 {
    x[1]
}

fn function(name: &str) -> Function {
    match name {
        "quadratic2" => quadratic2,
        "coupled_quadratic4" => coupled_quadratic4,
        "rosenbrock2" => rosenbrock2,
        "distance2" => distance2,
        "product2" => product2,
        "half_plane" => half_plane,
        "unit_disc" => unit_disc,
        "disc_1_5" => disc_1_5,
        "upper_half" => upper_half,
        "minus_half_plane" => |x| -half_plane(x),
        other => panic!("unknown fixture function {other}"),
    }
}

fn at_least_zero(functions: &[Function]) -> Constraints {
    functions.iter().fold(Constraints::new(), |c, &g| {
        c.at_least_zero(move |x| vec![g(x)])
    })
}

/// Runs `optimizer` on `f`, recording every point and value in call order.
fn run(optimizer: &Cobyla, f: Function, start: &[f64]) -> (OptimizeResult, Vec<(Vec<f64>, f64)>) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let value = f(x);
        calls.push((x.to_vec(), value));
        Ok(Evaluation::value_only(value))
    };
    let result = optimizer.minimize(&mut cost, start).expect("run succeeds");
    (result, calls)
}

fn load() -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/cobyla.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixture: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    fixture["cases"].as_array().expect("cases").clone()
}

fn fixture_optimizer(case: &Value) -> (Cobyla, Vec<Function>) {
    let names = case["constraints"].as_array().expect("constraints");
    let constraints: Vec<Function> = names
        .iter()
        .map(|c| function(c.as_str().expect("constraint name")))
        .collect();
    let bounds = case["bounds"].as_array().map(|pairs| {
        let pairs: Vec<_> = pairs
            .iter()
            .map(|p| (p[0].as_f64(), p[1].as_f64()))
            .collect();
        Bounds::new(&pairs).expect("fixture bounds")
    });
    let options = &case["options"];
    let optimizer = Cobyla {
        initial_radius: num(&options["rhobeg"]),
        final_radius: num(&options["tol"]),
        max_evaluations: options["maxiter"].as_u64().expect("maxiter") as usize,
        feasibility_tolerance: num(&options["catol"]),
        constraints: Some(at_least_zero(&constraints)),
        bounds,
    };
    (optimizer, constraints)
}

#[test]
fn runs_follow_scipy() {
    let cases = load();
    assert_eq!(cases.len(), 11);
    for case in &cases {
        let name = case["name"].as_str().expect("name");
        let (optimizer, constraints) = fixture_optimizer(case);
        let f = function(case["function"].as_str().expect("function"));
        let (result, calls) = run(&optimizer, f, &floats(&case["start"]));

        let expected = case["evaluations"].as_array().expect("evaluations");
        assert_eq!(expected.len() as u64, case["stable"].as_u64().unwrap());
        assert!(calls.len() >= expected.len(), "{name}: {}", calls.len());
        for (k, (e, (x, value))) in expected.iter().zip(&calls).enumerate() {
            let off = distance(x, &floats(&e["x"]));
            assert!(
                off <= POINT_TOLERANCE,
                "{name}, evaluation {k}: off by {off:e}"
            );
            // The same expressions as the generator's, up to the distance of the points.
            assert!(
                (value - num(&e["value"])).abs() <= 1e-7,
                "{name}, evaluation {k}"
            );
            for (g, v) in constraints.iter().zip(floats(&e["constraints"])) {
                assert!((g(x) - v).abs() <= 1e-7, "{name}, evaluation {k}");
            }
        }
        // The design asks for the end of whole runs only. The port gives SciPy's end bit
        // for bit on every case, so all of them are checked, within the design's tolerance.
        let off = distance(&result.x, &floats(&case["x"]));
        assert!(off <= FINAL_TOLERANCE, "{name}: final x off by {off:e}");
        let evaluations = result.evaluations as u64;
        assert_eq!(evaluations, case["nfev"].as_u64().unwrap(), "{name}");
        let reason = match case["status"].as_i64().expect("status") {
            1 => StopReason::RadiusTolerance,
            2 => StopReason::MaxEvaluations,
            other => panic!("{name}: status {other}"),
        };
        assert_eq!(result.reason, reason, "{name}");
        assert_eq!(result.converged, reason == StopReason::RadiusTolerance);
        let violation = result.max_violation.expect("COBYLA reports it");
        let off = (violation - num(&case["maxcv"])).abs();
        assert!(off <= FINAL_TOLERANCE, "{name}: violation off by {off:e}");
    }
}

fn precise(constraints: Constraints) -> Cobyla {
    Cobyla {
        initial_radius: 0.5,
        final_radius: 1e-8,
        max_evaluations: 5000,
        constraints: Some(constraints),
        ..Cobyla::default()
    }
}

fn assert_minimum(name: &str, result: &OptimizeResult, minimum: &[f64]) {
    let off = distance(&result.x, minimum);
    assert!(off <= 1e-6, "{name}: {:?} is off by {off:e}", result.x);
    assert!(result.converged, "{name}: {:?}", result.reason);
    assert_eq!(result.reason, StopReason::RadiusTolerance, "{name}");
    let violation = result.max_violation.expect("COBYLA reports it");
    assert!(violation <= FEASIBILITY, "{name}: {violation:e}");
}

#[test]
fn analytic_constrained_minima() {
    let start = [0.3, -0.2];
    let disc = [2.0 / 5.0f64.sqrt(), 1.0 / 5.0f64.sqrt()];
    let half = precise(at_least_zero(&[half_plane]));
    assert_minimum("half-plane", &run(&half, distance2, &start).0, &[1.0, 0.0]);
    let line = precise(Constraints::new().equal_zero(|x| vec![half_plane(x)]));
    assert_minimum("line", &run(&line, distance2, &start).0, &[1.0, 0.0]);
    let unit = precise(at_least_zero(&[unit_disc]));
    assert_minimum("disc", &run(&unit, distance2, &start).0, &disc);
    assert_minimum(
        "disc, infeasible start",
        &run(&unit, distance2, &[3.0, 2.6]).0,
        &disc,
    );
    let boxed = Cobyla {
        bounds: Some(Bounds::new(&[(Some(-0.25), Some(0.5)), (None, Some(0.75))]).unwrap()),
        ..precise(Constraints::new())
    };
    assert_minimum("box", &run(&boxed, distance2, &[0.1, -0.2]).0, &[0.5, 0.75]);
}

#[test]
fn an_equality_binds_from_both_sides() {
    // (2, 1) lies where `h < 0`; (−1, −1) lies where `h > 0`, so the second half of the
    // equality has to hold it.
    let line = precise(Constraints::new().equal_zero(|x| vec![half_plane(x)]));
    let below = |x: &[f64]| (x[0] + 1.0) * (x[0] + 1.0) + (x[1] + 1.0) * (x[1] + 1.0);
    let result = run(&line, below, &[0.3, -0.2]).0;
    assert_minimum("line from below", &result, &[0.5, 0.5]);
}

#[test]
fn contradictory_constraints_are_infeasible() {
    let c = Constraints::new().at_least_zero(|x| vec![x[0] - 1.0, -x[0]]);
    let (result, _) = run(&precise(c), |x| x[0] * x[0], &[0.2]);
    assert_eq!(result.reason, StopReason::Infeasible);
    assert!(!result.converged);
    let violation = result.max_violation.unwrap();
    assert!((violation - 0.5).abs() <= 1e-6, "{violation}");
}

/// The unit-disc problem stopped at a coarse radius.
fn coarse(final_radius: f64) -> Cobyla {
    Cobyla {
        initial_radius: 0.5,
        final_radius,
        constraints: Some(at_least_zero(&[unit_disc])),
        ..Cobyla::default()
    }
}

#[test]
fn a_violating_end_falls_back_to_a_feasible_point() {
    let (result, _) = run(&coarse(0.05), distance2, &[0.0, 0.0]);
    assert_eq!(result.reason, StopReason::RadiusTolerance);
    assert!(!result.converged);
    assert_eq!(result.x, [0.5, 0.5]);
    assert_eq!(result.value, 2.5);
    assert_eq!(result.max_violation.map(f64::to_bits), Some(0));

    // With SciPy's violation within the tolerance, the run converges at SciPy's point.
    let tolerant = Cobyla {
        feasibility_tolerance: 1e-2,
        ..coarse(0.05)
    };
    let (result, _) = run(&tolerant, distance2, &[0.0, 0.0]);
    assert!(result.converged);
    let violation = result.max_violation.unwrap();
    assert!((violation - 5.0e-3).abs() < 1e-4, "{violation}");
}

#[test]
fn no_feasible_evaluation_is_infeasible() {
    let (result, calls) = run(&coarse(0.1), distance2, &[3.0, 2.6]);
    assert_eq!(result.reason, StopReason::Infeasible);
    assert!(!result.converged);
    let least = calls
        .iter()
        .map(|(x, _)| -unit_disc(x))
        .fold(f64::INFINITY, f64::min);
    assert!(least > FEASIBILITY);
    assert_eq!(result.max_violation, Some(least));
}

/// The point D4 falls back to: the lowest cost among `calls` within the tolerance, else
/// the least violation; the first of equals. Also whether it is within the tolerance.
fn fallback(calls: &[(Vec<f64>, f64)], violation: Function) -> (Vec<f64>, bool) {
    let mut best: Option<(&Vec<f64>, f64)> = None;
    let mut least: Option<(&Vec<f64>, f64)> = None;
    for (x, value) in calls {
        let v = violation(x);
        if v <= FEASIBILITY && best.is_none_or(|b| *value < b.1) {
            best = Some((x, *value));
        }
        if least.is_none_or(|l| v < l.1) {
            least = Some((x, v));
        }
    }
    let (x, _) = best.or(least).expect("at least one call");
    (x.clone(), best.is_some())
}

#[test]
fn a_run_cut_by_the_limit_returns_a_feasible_point_if_it_has_one() {
    let violation: Function = |x| f64::max(0.0, -unit_disc(x));
    let (mut best_vertex, mut feasible_fallback, mut least_violation) = (0, 0, 0);
    for start in [[0.0, 0.0], [0.9, 0.9], [3.0, 2.6]] {
        for max_evaluations in 3..30 {
            let optimizer = Cobyla {
                max_evaluations,
                ..coarse(1e-4)
            };
            let (result, calls) = run(&optimizer, distance2, &start);
            assert_eq!(result.reason, StopReason::MaxEvaluations);
            assert!(!result.converged);
            assert_eq!(result.evaluations, max_evaluations);
            assert_eq!(result.value, distance2(&result.x));
            assert_eq!(result.max_violation, Some(violation(&result.x)));
            let (x, feasible) = fallback(&calls, violation);
            assert_eq!(violation(&result.x) <= FEASIBILITY, feasible);
            if !feasible {
                assert_eq!(result.x, x);
                least_violation += 1;
            } else if result.x != x {
                // SciPy's point, the best vertex by merit, is itself within the tolerance.
                best_vertex += 1;
            } else if result.history.last().unwrap().value != result.value {
                feasible_fallback += 1;
            }
        }
    }
    assert!(best_vertex > 0 && feasible_fallback > 0 && least_violation > 0);
}

#[test]
fn bounds_are_the_constraints_written_by_hand() {
    let pairs = [(Some(-0.25), Some(0.5)), (None, Some(0.75))];
    let with_bounds = Cobyla {
        bounds: Some(Bounds::new(&pairs).unwrap()),
        ..precise(at_least_zero(&[unit_disc]))
    };
    let by_hand = precise(
        at_least_zero(&[unit_disc])
            .at_least_zero(|x| vec![x[0] - -0.25])
            .at_least_zero(|x| vec![0.5 - x[0], 0.75 - x[1]]),
    );
    let (a, a_calls) = run(&with_bounds, distance2, &[0.1, -0.2]);
    let (b, b_calls) = run(&by_hand, distance2, &[0.1, -0.2]);
    assert_eq!(a_calls.len(), b_calls.len());
    for ((x, _), (y, _)) in a_calls.iter().zip(&b_calls) {
        assert_eq!(bits(x), bits(y));
    }
    assert_eq!(a, b);
    // The box holds at the end, not during the run.
    assert!(a_calls.iter().any(|(x, _)| x[0] > 0.5));
}

#[test]
fn accounting_and_requests() {
    let constraint_calls = Arc::new(Mutex::new(Vec::new()));
    let seen = constraint_calls.clone();
    let optimizer = Cobyla {
        initial_radius: 0.5,
        constraints: Some(Constraints::new().at_least_zero(move |x| {
            seen.lock().unwrap().push(x.to_vec());
            vec![unit_disc(x)]
        })),
        ..Cobyla::default()
    };
    let mut points = Vec::new();
    let mut cost = |x: &[f64], request: &Request| -> Result<Evaluation, Infallible> {
        assert_eq!(*request, Request::value());
        points.push(x.to_vec());
        // A gradient nobody asked for is ignored, even a wrong one.
        let e = Evaluation::with_gradient(distance2(x), vec![f64::NAN]);
        Ok(e.with_shots(points.len() as u64))
    };
    let result = optimizer
        .minimize_requested(&mut cost, &[0.3, -0.2])
        .unwrap();
    let n = points.len();
    assert_eq!(result.evaluations, n);
    assert_eq!(result.evaluations, result.iterations + 2 + 1);
    assert_eq!(*constraint_calls.lock().unwrap(), points);
    assert_eq!(result.shots, Some((n * (n + 1) / 2) as u64));

    assert_eq!(result.history.len(), result.iterations + 1);
    for (k, step) in result.history.iter().enumerate() {
        assert_eq!(step.iteration, k);
        assert_eq!(step.gradient_norm, None);
        let calls = (k + 3) as u64;
        assert_eq!(step.shots, Some(calls * (calls + 1) / 2));
        assert!(points[..k + 3].iter().any(|x| distance2(x) == step.value));
    }
}

#[test]
fn history_is_the_lowest_cost_without_constraints() {
    // Without constraints the merit is the cost.
    let optimizer = Cobyla::default();
    let (result, calls) = run(&optimizer, quadratic2, &[0.3, -0.7]);
    let mut lowest = calls[..3].iter().fold(f64::INFINITY, |m, c| m.min(c.1));
    for (k, step) in result.history.iter().enumerate() {
        lowest = lowest.min(calls[k + 2].1);
        assert_eq!(step.value, lowest, "iteration {k}");
    }
    assert_eq!(result.max_violation.map(f64::to_bits), Some(0));
}

#[test]
fn repeated_runs_are_bitwise_equal() {
    let optimizer = precise(at_least_zero(&[unit_disc]));
    let first = run(&optimizer, distance2, &[0.3, -0.2]).0;
    let again = run(&optimizer.clone(), distance2, &[0.3, -0.2]).0;
    assert_eq!(first, again);
}

#[test]
fn degenerate_constraints_do_not_stop_a_run() {
    // Gradients that vanish or coincide: `TRSTLP` must drop or refuse constraints.
    let c = Constraints::new()
        .at_least_zero(|_| vec![-1e-5, 0.0])
        .at_least_zero(|x| vec![half_plane(x), half_plane(x), 2.0 * half_plane(x)])
        .at_least_zero(|_| Vec::new());
    let result = run(&precise(c), distance2, &[0.3, -0.2]).0;
    assert!(result.converged);
    assert_eq!(result.max_violation, Some(1e-5));
    // The constant violation lets the half-plane be violated as much.
    assert!(distance(&result.x, &[1.0, 0.0]) <= 1e-5, "{:?}", result.x);

    // A constant violated constraint alone: the gradient is zero with nothing active.
    let c = Constraints::new().at_least_zero(|_| vec![-1.0]);
    let result = run(&precise(c), distance2, &[0.3, -0.2]).0;
    assert_eq!(result.reason, StopReason::Infeasible);
    assert_eq!(result.max_violation, Some(1.0));
}

/// The constrained VQE run of D8: entanglement bounded by a concurrence of 1/2.
#[test]
fn vqe_with_bounded_entanglement() {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]).unwrap();
    let mut ansatz = Circuit::new(2, 0);
    ansatz
        .ry(Angle::param(0), 0)
        .and_then(|c| c.ry(Angle::param(1), 1))
        .and_then(|c| c.cx(0, 1))
        .and_then(|c| c.ry(Angle::param(2), 0))
        .and_then(|c| c.ry(Angle::param(3), 1))
        .unwrap();
    let pi = std::f64::consts::PI;
    let optimizer = Cobyla {
        initial_radius: 0.5,
        constraints: Some(Constraints::new().at_least_zero(|x| {
            let concurrence = x[0].sin() * x[1].cos();
            vec![0.25 - concurrence * concurrence]
        })),
        bounds: Some(Bounds::new(&[(Some(-pi), Some(pi)); 4]).unwrap()),
        ..Cobyla::default()
    };
    let mut cost = |x: &[f64]| {
        let g = qcore_rt::gradient(&ansatz, &h, x)?;
        Ok::<_, qcore_sim::SimError>(Evaluation::value_only(g.value))
    };
    let result = optimizer
        .minimize(&mut cost, &[0.5, -0.5, 0.5, -0.5])
        .unwrap();
    assert!((result.value + 1.375).abs() <= 1e-6, "{}", result.value);
    assert!(result.converged);
    assert!(result.max_violation.unwrap() <= FEASIBILITY);
}

type Failed = OptimizeError<Infallible>;

fn error(optimizer: &Cobyla, start: &[f64]) -> Failed {
    optimizer
        .minimize(
            &mut |x: &[f64]| Ok(Evaluation::value_only(distance2(x))),
            start,
        )
        .expect_err("the run fails")
}

#[test]
fn options_out_of_range_are_refused() {
    let default = Cobyla::default;
    let refused = [
        Cobyla {
            initial_radius: 0.0,
            ..default()
        },
        Cobyla {
            initial_radius: f64::NAN,
            ..default()
        },
        Cobyla {
            initial_radius: f64::INFINITY,
            ..default()
        },
        Cobyla {
            final_radius: 0.0,
            ..default()
        },
        Cobyla {
            final_radius: f64::NAN,
            ..default()
        },
        Cobyla {
            final_radius: 1.5,
            ..default()
        },
        Cobyla {
            feasibility_tolerance: -1e-9,
            ..default()
        },
        Cobyla {
            feasibility_tolerance: f64::INFINITY,
            ..default()
        },
        Cobyla {
            max_evaluations: 2,
            ..default()
        },
        Cobyla {
            bounds: Some(Bounds::new(&[(None, None)]).unwrap()),
            ..default()
        },
        Cobyla {
            bounds: Some(Bounds::new(&[(Some(0.0), None), (None, Some(-0.5))]).unwrap()),
            ..default()
        },
    ];
    for optimizer in refused {
        let e = error(&optimizer, &[0.0, 0.0]);
        assert!(
            matches!(e, OptimizeError::InvalidOptions(_)),
            "{optimizer:?}: {e:?}"
        );
    }
    assert!(matches!(
        error(&default(), &[]),
        OptimizeError::InvalidOptions(_)
    ));
    assert!(matches!(
        error(&default(), &[0.0, f64::NAN]),
        OptimizeError::NonFinite
    ));

    // The limits of the ranges are allowed.
    let edge = Cobyla {
        final_radius: 1.0,
        feasibility_tolerance: 0.0,
        max_evaluations: 3,
        ..default()
    };
    assert_eq!(run(&edge, distance2, &[0.0, 0.0]).0.evaluations, 3);
}

#[test]
fn constraints_that_misbehave_end_the_run() {
    // `bad` from the third call on.
    let after_two = |good: Vec<f64>, bad: Vec<f64>| {
        let calls = AtomicUsize::new(0);
        move |_: &[f64]| {
            if calls.fetch_add(1, Ordering::Relaxed) < 2 {
                good.clone()
            } else {
                bad.clone()
            }
        }
    };
    let with = |c: Constraints| Cobyla {
        constraints: Some(c),
        ..Cobyla::default()
    };
    for bad in [f64::NAN, f64::INFINITY] {
        let c = Constraints::new().at_least_zero(after_two(vec![1.0], vec![bad]));
        assert!(matches!(
            error(&with(c), &[0.0, 0.0]),
            OptimizeError::NonFinite
        ));
    }
    for (good, bad) in [(vec![1.0], vec![1.0, 1.0]), (vec![1.0, 1.0], vec![1.0])] {
        let (expected_len, got_len) = (good.len(), bad.len());
        let first = Constraints::new().at_least_zero(|x| vec![x[0]]);
        for c in [
            first
                .clone()
                .at_least_zero(after_two(good.clone(), bad.clone())),
            first.equal_zero(after_two(good, bad)),
        ] {
            match error(&with(c), &[0.0, 0.0]) {
                OptimizeError::DimensionMismatch { expected, got } => {
                    assert_eq!((expected, got), (expected_len, got_len));
                }
                other => panic!("{other:?}"),
            }
        }
    }
}

#[test]
fn a_step_that_overflows_is_a_rounding_error() {
    // The difference of the two values is infinite, so the linear model has no step.
    let cliff: Function = |x| if x[0] > 0.1 { 1.5e308 } else { -1.5e308 };
    let (result, calls) = run(&Cobyla::default(), cliff, &[0.0, 0.0]);
    assert_eq!(result.reason, StopReason::RoundingErrors);
    assert!(!result.converged);
    assert_eq!(calls.len(), 3);
    assert_eq!(result.value, -1.5e308);
}

#[test]
fn constraints_print_their_number() {
    let c = at_least_zero(&[unit_disc, half_plane]);
    assert_eq!(format!("{c:?}"), "Constraints { functions: 2 }");
}
