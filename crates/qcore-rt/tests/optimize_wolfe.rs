//! Strong-Wolfe line search for L-BFGS (M22, `docs/optimizer-extensions.md` D4 and D6):
//! the search against SciPy 1.15.3's `scalar_search_wolfe2` (`fixtures/scipy/wolfe.json`
//! from `tools/gen_scipy_fixtures.py`), and L-BFGS runs with it.

use qcore_rt::optimize::{
    strong_wolfe_search, Evaluation, Lbfgs, LineSearch, Optimizer, StopReason,
};
use serde_json::Value;
use std::convert::Infallible;

const TOLERANCE: f64 = 1e-12;
const C1: f64 = 1e-4;
const C2: f64 = 0.9;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/wolfe.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|a| a.as_f64().expect("number"))
        .collect()
}

/// `1e-12` absolute, relative to the magnitude for values above 1 (the Rosenbrock
/// trial values reach 10¹¹).
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
}

// The cost functions of `tools/gen_scipy_fixtures.py`, in the same order of operations.

fn quadratic2(x: &[f64]) -> (f64, Vec<f64>) {
    let a = x[0] - 1.0;
    let b = x[1] + 2.0;
    let value = a * a + 4.0 * (b * b) + x[0] * x[1];
    (value, vec![2.0 * a + x[1], 8.0 * b + x[0]])
}

fn quadratic4(x: &[f64]) -> (f64, Vec<f64>) {
    let c = [1.0, 2.0, 5.0, 10.0];
    let t = [1.0, -1.0, 0.5, 2.0];
    let mut value = 0.0;
    let mut gradient = Vec::new();
    for i in 0..4 {
        let d = x[i] - t[i];
        value += c[i] * (d * d);
        gradient.push(2.0 * c[i] * d);
    }
    (value, gradient)
}

fn rosenbrock2(x: &[f64]) -> (f64, Vec<f64>) {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    let value = 100.0 * (a * a) + b * b;
    (value, vec![-400.0 * x[0] * a - 2.0 * b, 200.0 * a])
}

fn linear1(x: &[f64]) -> (f64, Vec<f64>) {
    (-x[0], vec![-1.0])
}

fn function(name: &str) -> fn(&[f64]) -> (f64, Vec<f64>) {
    match name {
        "quadratic2" => quadratic2,
        "quadratic4" => quadratic4,
        "rosenbrock2" => rosenbrock2,
        "linear1" => linear1,
        other => panic!("unknown fixture function {other}"),
    }
}

/// Python's `total = 0.0; total = total + u * v`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut total = 0.0;
    for (u, v) in a.iter().zip(b) {
        total += u * v;
    }
    total
}

fn cost_of(
    f: fn(&[f64]) -> (f64, Vec<f64>),
) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x| {
        let (value, gradient) = f(x);
        Ok(Evaluation::with_gradient(value, gradient))
    }
}

#[test]
fn search_matches_scipy_on_every_fixture_case() {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let f = function(case["function"].as_str().unwrap());
        let x = floats(&case["x"]);
        let d = floats(&case["direction"]);

        let (f0, g0) = f(&x);
        let slope0 = dot(&g0, &d);
        assert!(close(f0, case["value0"].as_f64().unwrap()), "{name}: φ(0)");
        assert!(
            close(slope0, case["slope0"].as_f64().unwrap()),
            "{name}: φ'(0)"
        );

        let mut trials: Vec<(f64, f64, f64)> = Vec::new();
        let mut phi = |alpha: f64| -> Result<(f64, f64), Infallible> {
            let point: Vec<f64> = x.iter().zip(&d).map(|(xi, di)| xi + alpha * di).collect();
            let (value, gradient) = f(&point);
            let slope = dot(&gradient, &d);
            trials.push((alpha, value, slope));
            Ok((value, slope))
        };
        let found = strong_wolfe_search(&mut phi, f0, slope0).unwrap();

        // One evaluation per SciPy φ call, at the same step lengths.
        let phi_calls = case["phi_calls"].as_array().unwrap();
        assert_eq!(trials.len(), phi_calls.len(), "{name}: evaluations");
        for (k, ((alpha, value, _), call)) in trials.iter().zip(phi_calls).enumerate() {
            let want_alpha = call["alpha"].as_f64().unwrap();
            let want_value = call["value"].as_f64().unwrap();
            assert!(
                close(*alpha, want_alpha),
                "{name}: trial {k} α {alpha} vs {want_alpha}"
            );
            assert!(
                close(*value, want_value),
                "{name}: trial {k} φ {value} vs {want_value}"
            );
        }
        // SciPy asks for φ' only at a step it has evaluated φ at (D4).
        for call in case["derphi_calls"].as_array().unwrap() {
            let alpha = call["alpha"].as_f64().unwrap();
            let slope = call["slope"].as_f64().unwrap();
            let trial = trials
                .iter()
                .find(|t| close(t.0, alpha))
                .unwrap_or_else(|| panic!("{name}: φ' at {alpha} without a trial"));
            assert!(close(trial.2, slope), "{name}: φ'({alpha})");
        }

        if case["converged"].as_bool().unwrap() {
            let (alpha, value, slope) = found.unwrap_or_else(|| panic!("{name}: no step"));
            let want = case["alpha_star"].as_f64().unwrap();
            assert!(close(alpha, want), "{name}: accepted α {alpha} vs {want}");
            assert!(close(value, case["value_star"].as_f64().unwrap()), "{name}");
            // The accepted step is the last one evaluated.
            assert_eq!(trials.last().unwrap(), &(alpha, value, slope), "{name}");
            assert!(
                value <= f0 + C1 * alpha * slope0,
                "{name}: sufficient decrease"
            );
            assert!(slope.abs() <= C2 * slope0.abs(), "{name}: curvature");
        } else {
            assert_eq!(found, None, "{name}: SciPy found no step");
        }
    }
}

/// `φ(α) = −α + 10·max(0, α − ½)²`: `α = 1` fails the decrease test, and the zoom's
/// first (quadratic) trial `α = 0.2` decreases enough but still has slope `−1`, so only
/// the curvature test on `|φ'|` sends the zoom on.
#[test]
fn zoom_rejects_a_step_that_is_still_steep() {
    let mut trials = Vec::new();
    let mut phi = |alpha: f64| -> Result<(f64, f64), Infallible> {
        let excess = (alpha - 0.5).max(0.0);
        trials.push(alpha);
        Ok((-alpha + 10.0 * (excess * excess), -1.0 + 20.0 * excess))
    };
    let (alpha, value, slope) = strong_wolfe_search(&mut phi, 0.0, -1.0).unwrap().unwrap();
    assert_eq!(&trials[..2], &[1.0, 0.2]);
    assert!(trials.len() > 2);
    assert!(value <= -(C1 * alpha), "sufficient decrease: φ'(0) = −1");
    assert!(slope.abs() <= C2, "curvature: φ'({alpha}) = {slope}");
}

/// The first L-BFGS iteration from `(−1.2, 1)` is the fixture's `steepest_unit` case:
/// the direction scaled by `min(1, 1/‖g‖₂)` and the search started at `α = 1`.
#[test]
fn lbfgs_first_iteration_is_the_scaled_scipy_search() {
    let fixture = load();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "rosenbrock2_steepest_unit")
        .expect("case");
    let x = floats(&case["x"]);
    let d = floats(&case["direction"]);
    let phi_calls = case["phi_calls"].as_array().unwrap();

    let mut points: Vec<Vec<f64>> = Vec::new();
    let mut cost = |p: &[f64]| -> Result<Evaluation, Infallible> {
        points.push(p.to_vec());
        let (value, gradient) = rosenbrock2(p);
        Ok(Evaluation::with_gradient(value, gradient))
    };
    let optimizer = Lbfgs {
        max_iterations: 1,
        line_search: LineSearch::StrongWolfe,
        ..Default::default()
    };
    let r = optimizer.minimize(&mut cost, &x).unwrap();

    assert_eq!(r.iterations, 1);
    assert_eq!(r.evaluations, 1 + phi_calls.len());
    assert_eq!(points.len(), r.evaluations);
    for (point, call) in points[1..].iter().zip(phi_calls) {
        let alpha = call["alpha"].as_f64().unwrap();
        for i in 0..2 {
            assert!(close(point[i], x[i] + alpha * d[i]), "trial at α {alpha}");
        }
    }
    let alpha_star = case["alpha_star"].as_f64().unwrap();
    for i in 0..2 {
        assert!(close(r.x[i], x[i] + alpha_star * d[i]));
    }
    assert!(close(r.value, case["value_star"].as_f64().unwrap()));
}

/// Every accepted step meets both strong-Wolfe conditions, and the run reaches the
/// minimum. With `s = α·d` and `α > 0` the conditions read
/// `f(x + s) ≤ f(x) + c₁·gᵀs` and `|g(x + s)ᵀs| ≤ c₂·|gᵀs|`.
#[test]
fn lbfgs_strong_wolfe_solves_rosenbrock_with_wolfe_steps() {
    let optimizer = Lbfgs {
        line_search: LineSearch::StrongWolfe,
        ..Default::default()
    };
    let mut cost = cost_of(rosenbrock2);
    let r = optimizer.minimize(&mut cost, &[-1.2, 1.0]).unwrap();
    assert!(r.converged, "{:?}", r.reason);
    assert_eq!(r.reason, StopReason::GradientTolerance);
    assert!(
        (r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] - 1.0).abs() < 1e-6,
        "{:?}",
        r.x
    );
    assert!(r.iterations > 5);

    // Iterate k is the result of the same run cut at `max_iterations = k`.
    let iterates: Vec<Vec<f64>> = (0..=r.iterations)
        .map(|k| {
            let cut = Lbfgs {
                max_iterations: k,
                ..optimizer.clone()
            };
            cut.minimize(&mut cost_of(rosenbrock2), &[-1.2, 1.0])
                .unwrap()
                .x
        })
        .collect();
    assert_eq!(iterates.last().unwrap(), &r.x);
    for (k, pair) in iterates.windows(2).enumerate() {
        let (f0, g0) = rosenbrock2(&pair[0]);
        let (f1, g1) = rosenbrock2(&pair[1]);
        let s: Vec<f64> = pair[1].iter().zip(&pair[0]).map(|(a, b)| a - b).collect();
        let slope0 = dot(&g0, &s);
        let slope1 = dot(&g1, &s);
        assert!(slope0 < 0.0, "step {k}: not a descent step");
        assert!(f1 <= f0 + C1 * slope0, "step {k}: sufficient decrease");
        assert!(
            slope1.abs() <= C2 * slope0.abs(),
            "step {k}: curvature |{slope1}| > 0.9·|{slope0}|"
        );
    }
}

/// A search with no acceptable step stops the run like an exhausted Armijo search:
/// on `f = −x` the slope never shrinks, so the bracketing doubles ten times.
#[test]
fn lbfgs_strong_wolfe_failed_search_stops_with_max_iterations() {
    let optimizer = Lbfgs {
        line_search: LineSearch::StrongWolfe,
        ..Default::default()
    };
    let r = optimizer.minimize(&mut cost_of(linear1), &[0.0]).unwrap();
    assert_eq!(r.reason, StopReason::MaxIterations);
    assert!(!r.converged);
    assert_eq!(r.iterations, 0);
    assert_eq!(r.x, vec![0.0]);
    assert_eq!(r.value, 0.0);
    // The start, then SciPy's 11 φ calls (α = 1, 2, …, 1024).
    assert_eq!(r.evaluations, 12);
}

/// The default search is Armijo, and `max_line_search_steps` does not limit the
/// strong-Wolfe search.
#[test]
fn line_search_defaults_to_armijo() {
    assert_eq!(Lbfgs::default().line_search, LineSearch::Armijo);
    assert_eq!(LineSearch::default(), LineSearch::Armijo);
    let tight = Lbfgs {
        line_search: LineSearch::StrongWolfe,
        max_line_search_steps: 0,
        ..Default::default()
    };
    let loose = Lbfgs {
        line_search: LineSearch::StrongWolfe,
        ..Default::default()
    };
    let a = tight
        .minimize(&mut cost_of(rosenbrock2), &[-1.2, 1.0])
        .unwrap();
    let b = loose
        .minimize(&mut cost_of(rosenbrock2), &[-1.2, 1.0])
        .unwrap();
    assert_eq!(a, b);
}
