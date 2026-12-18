//! Trust-region Newton-CG (M25, `docs/newton-cg-lbfgsb.md` D4 and D6): every evaluated
//! point and value, the iteration count and the stop reason against SciPy 1.15.3's
//! `minimize(method="trust-ncg")` (`fixtures/scipy/trust_ncg.json` from
//! `tools/gen_scipy_fixtures.py`), plus the analytic and error tests of the design.

use qcore_rt::optimize::{
    Evaluation, OptimizeError, OptimizeResult, Optimizer, StopReason, TrustNcg,
};
use serde_json::Value;
use std::convert::Infallible;

/// Owner decision 3: `1e-12` relative for the pure-Python references.
const TOLERANCE: f64 = 1e-12;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/trust_ncg.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(num).collect()
}

/// `1e-12` relative, absolute below magnitude 1.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

// The generator's cost functions (`*_h`), in its order of operations.

fn quadratic2(x: &[f64]) -> Evaluation {
    let a = x[0] - 1.0;
    let b = x[1] + 2.0;
    let value = a * a + 4.0 * (b * b) + x[0] * x[1];
    let gradient = vec![2.0 * a + x[1], 8.0 * b + x[0]];
    Evaluation::with_hessian(value, gradient, vec![2.0, 1.0, 1.0, 8.0])
}

fn quadratic4(x: &[f64]) -> Evaluation {
    let c = [1.0, 2.0, 5.0, 10.0];
    let t = [1.0, -1.0, 0.5, 2.0];
    let mut value = 0.0;
    let mut gradient = Vec::new();
    for i in 0..4 {
        let d = x[i] - t[i];
        value += c[i] * (d * d);
        gradient.push(2.0 * c[i] * d);
    }
    let mut hessian = vec![0.0; 16];
    for i in 0..4 {
        hessian[i * 4 + i] = 2.0 * c[i];
    }
    Evaluation::with_hessian(value, gradient, hessian)
}

fn rosenbrock2(x: &[f64]) -> Evaluation {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    let value = 100.0 * (a * a) + b * b;
    let gradient = vec![-400.0 * x[0] * a - 2.0 * b, 200.0 * a];
    let h00 = 1200.0 * (x[0] * x[0]) - 400.0 * x[1] + 2.0;
    let h01 = -400.0 * x[0];
    Evaluation::with_hessian(value, gradient, vec![h00, h01, h01, 200.0])
}

fn saddle2(x: &[f64]) -> Evaluation {
    let a = x[0];
    let b = x[1];
    let b2 = b * b;
    let value = a * a - b2 + b2 * b2;
    let gradient = vec![2.0 * a, -2.0 * b + 4.0 * (b2 * b)];
    Evaluation::with_hessian(value, gradient, vec![2.0, 0.0, 0.0, -2.0 + 12.0 * b2])
}

fn function(name: &str) -> fn(&[f64]) -> Evaluation {
    match name {
        "quadratic2" => quadratic2,
        "quadratic4" => quadratic4,
        "rosenbrock2" => rosenbrock2,
        "saddle2" => saddle2,
        other => panic!("unknown fixture function {other}"),
    }
}

/// The fixture's SciPy options as `TrustNcg`, with SciPy's defaults where a case
/// leaves one out (`maxiter = 200·P`, `gtol = 1e-4`).
fn optimizer(options: &Value, n: usize) -> TrustNcg {
    let get = |key: &str, default: f64| options.get(key).map_or(default, num);
    TrustNcg {
        initial_radius: get("initial_trust_radius", 1.0),
        max_radius: get("max_trust_radius", 1000.0),
        eta: get("eta", 0.15),
        max_iterations: options
            .get("maxiter")
            .map_or(200 * n, |v| v.as_u64().expect("maxiter") as usize),
        gradient_tolerance: get("gtol", 1e-4),
        value_tolerance: 0.0,
    }
}

/// Runs `optimizer` on `f` from `start`, recording every point and value in call order.
fn run(
    optimizer: &TrustNcg,
    f: fn(&[f64]) -> Evaluation,
    start: &[f64],
) -> (OptimizeResult, Vec<(Vec<f64>, f64)>) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let e = f(x);
        calls.push((x.to_vec(), e.value));
        Ok(e)
    };
    let result = optimizer.minimize(&mut cost, start).expect("run succeeds");
    (result, calls)
}

/// SciPy's calls with consecutive calls at one point (fun, jac, hess) merged: one entry
/// per evaluated point, with its value.
fn scipy_points(case: &Value) -> Vec<(Vec<f64>, f64)> {
    let mut points: Vec<(Vec<f64>, f64)> = Vec::new();
    for call in case["calls"].as_array().expect("calls") {
        let x = floats(&call["x"]);
        if points.last().is_some_and(|(last, _)| *last == x) {
            continue;
        }
        assert_eq!(call["kind"], "fun", "a new point starts with fun");
        points.push((x, num(&call["value"])));
    }
    points
}

#[test]
fn matches_scipy_trust_ncg() {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let start = floats(&case["start"]);
        let f = function(case["function"].as_str().expect("function"));
        let (result, calls) = run(&optimizer(&case["options"], start.len()), f, &start);

        let want = scipy_points(case);
        assert_eq!(calls.len(), want.len(), "{name}: evaluations");
        for (i, ((x, v), (wx, wv))) in calls.iter().zip(&want).enumerate() {
            for (a, b) in x.iter().zip(wx) {
                assert!(close(*a, *b), "{name}: point {i}: {x:?} vs {wx:?}");
            }
            assert!(close(*v, *wv), "{name}: value {i}: {v} vs {wv}");
        }

        let scipy = &case["result"];
        assert_eq!(
            result.iterations as u64,
            scipy["nit"].as_u64().unwrap(),
            "{name}"
        );
        for (a, b) in result.x.iter().zip(floats(&scipy["x"])) {
            assert!(close(*a, b), "{name}: final point {:?}", result.x);
        }
        assert!(
            close(result.value, num(&scipy["fun"])),
            "{name}: final value"
        );
        let (reason, converged) = match scipy["status"].as_u64().unwrap() {
            0 => (StopReason::GradientTolerance, true),
            1 | 2 => (StopReason::MaxIterations, false),
            s => panic!("{name}: unexpected status {s}"),
        };
        assert_eq!(
            (result.reason, result.converged),
            (reason, converged),
            "{name}"
        );

        // One history entry per iteration, the start included, at SciPy's iterates.
        let iterates = case["iterates"].as_array().expect("iterates");
        assert_eq!(result.history.len(), iterates.len() + 1, "{name}: history");
        for (step, it) in result.history[1..].iter().zip(iterates) {
            assert!(
                close(step.value, num(&it["value"])),
                "{name}: iterate value"
            );
        }
    }
}

/// Steps from each iterate, rejected ones included: never longer than `max_radius`.
#[test]
fn steps_never_exceed_the_largest_radius() {
    let fixture = load();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "rosenbrock2_small_max_radius")
        .expect("case");
    assert_eq!(case["radius_reached_max"], true);
    let options = optimizer(&case["options"], 2);
    let mut x = floats(&case["start"]);
    let (_, calls) = run(&options, rosenbrock2, &x);
    let mut f = calls[0].1;
    let mut longest = 0.0f64;
    for (point, value) in &calls[1..] {
        let step: Vec<f64> = point.iter().zip(&x).map(|(a, b)| a - b).collect();
        longest = longest.max(norm2(&step));
        if *value < f {
            // On this case every decrease is accepted (ρ > eta).
            x = point.clone();
            f = *value;
        }
    }
    assert!(longest <= options.max_radius * (1.0 + 1e-12), "{longest}");
    // The cap binds: some step is (nearly) max_radius long.
    assert!(longest >= options.max_radius * (1.0 - 1e-9), "{longest}");
}

#[test]
fn escapes_the_saddle() {
    for start in [[0.5, 0.01], [0.0, 1e-3], [-0.2, -0.05]] {
        let (result, _) = run(
            &TrustNcg {
                gradient_tolerance: 1e-10,
                ..TrustNcg::default()
            },
            saddle2,
            &start,
        );
        // Near the minimum the model can predict no decrease in floating point (SciPy's
        // status 2), so the stop reason is not asserted; the point is.
        let target = 0.5f64.sqrt().copysign(result.x[1]);
        assert!(result.x[0].abs() < 1e-6, "{:?}", result.x);
        assert!((result.x[1] - target).abs() < 1e-6, "{:?}", result.x);
    }
}

#[test]
fn reaches_the_quadratic_minimum() {
    let (result, _) = run(&TrustNcg::default(), quadratic4, &[0.3, 0.2, -0.4, 1.0]);
    assert_eq!(result.reason, StopReason::GradientTolerance);
    for (a, b) in result.x.iter().zip([1.0, -1.0, 0.5, 2.0]) {
        assert!((a - b).abs() < 1e-8, "{:?}", result.x);
    }
}

#[test]
fn is_deterministic() {
    let a = run(&TrustNcg::default(), rosenbrock2, &[-1.2, 1.0]);
    let b = run(&TrustNcg::default(), rosenbrock2, &[-1.2, 1.0]);
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
}

#[test]
fn value_tolerance_stops_on_an_accepted_step() {
    let (result, _) = run(
        &TrustNcg {
            gradient_tolerance: 0.0,
            value_tolerance: 1e-6,
            ..TrustNcg::default()
        },
        rosenbrock2,
        &[-1.2, 1.0],
    );
    assert_eq!(result.reason, StopReason::ValueTolerance);
    assert!(result.converged);
}

#[test]
fn a_cost_without_a_hessian_fails_after_one_evaluation() {
    let mut calls = 0;
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        calls += 1;
        Ok(Evaluation::with_gradient(x[0] * x[0], vec![2.0 * x[0]]))
    };
    let err = TrustNcg::default().minimize(&mut cost, &[1.0]).unwrap_err();
    assert!(matches!(err, OptimizeError::HessianRequired), "{err:?}");
    assert_eq!(calls, 1);
}

#[test]
fn out_of_range_options_are_refused() {
    let bad = [
        TrustNcg {
            eta: 0.25,
            ..TrustNcg::default()
        },
        TrustNcg {
            eta: -0.1,
            ..TrustNcg::default()
        },
        TrustNcg {
            initial_radius: 0.0,
            ..TrustNcg::default()
        },
        TrustNcg {
            max_radius: -1.0,
            ..TrustNcg::default()
        },
        TrustNcg {
            initial_radius: 2.0,
            max_radius: 2.0,
            ..TrustNcg::default()
        },
        TrustNcg {
            gradient_tolerance: f64::NAN,
            ..TrustNcg::default()
        },
        TrustNcg {
            value_tolerance: -1.0,
            ..TrustNcg::default()
        },
    ];
    for options in bad {
        let mut calls = 0;
        let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
            calls += 1;
            Ok(quadratic2(x))
        };
        let err = options.minimize(&mut cost, &[0.0, 0.0]).unwrap_err();
        assert!(
            matches!(err, OptimizeError::InvalidOptions(_)),
            "{options:?}: {err:?}"
        );
        assert_eq!(calls, 0);
    }
}
