//! L-BFGS-B (M25, `docs/newton-cg-lbfgsb.md` D5 and D6): every evaluated point and
//! value (D6; gradients are not compared, the Rosenbrock gradient magnifies BLAS
//! summation differences past `1e-10`), the iteration count and the stop reason against SciPy 1.15.3's
//! `minimize(method="L-BFGS-B")` (`fixtures/scipy/lbfgsb.json` from
//! `tools/gen_scipy_fixtures.py`), plus the analytic and error tests of the design.

use qcore_rt::optimize::{
    Bounds, Evaluation, LbfgsB, OptimizeError, OptimizeResult, Optimizer, StopReason,
};
use serde_json::Value;
use std::convert::Infallible;

/// Owner decision 3: `1e-10` for the compiled L-BFGS-B.
const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/lbfgsb.json"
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

/// The owner's exception (#413): on the 36-iteration unbounded Rosenbrock run the
/// intermediate points drift from SciPy's by up to `7e-10` (rounding that starts at
/// `1e-16` and grows along the valley, then shrinks to `1e-14` at the end; the calls,
/// iterations and stop agree), so that case's path is compared within `1e-9` and its
/// final point within [`TOLERANCE`].
const LONG_PATH_TOLERANCE: f64 = 1e-9;
const LONG_PATH_CASE: &str = "rosenbrock2_unbounded";

/// `1e-10` relative, absolute below magnitude 1.
fn close(a: f64, b: f64) -> bool {
    close_within(a, b, TOLERANCE)
}

fn close_within(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * b.abs().max(1.0)
}

// The generator's cost functions, in its order of operations.

fn quadratic2(x: &[f64]) -> Evaluation {
    let a = x[0] - 1.0;
    let b = x[1] + 2.0;
    let value = a * a + 4.0 * (b * b) + x[0] * x[1];
    Evaluation::with_gradient(value, vec![2.0 * a + x[1], 8.0 * b + x[0]])
}

fn rosenbrock2(x: &[f64]) -> Evaluation {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    let value = 100.0 * (a * a) + b * b;
    Evaluation::with_gradient(value, vec![-400.0 * x[0] * a - 2.0 * b, 200.0 * a])
}

fn coupled4(x: &[f64]) -> Evaluation {
    let a = [
        [4.0, 1.0, 0.5, 0.0],
        [1.0, 3.0, 0.25, 0.5],
        [0.5, 0.25, 2.0, 0.75],
        [0.0, 0.5, 0.75, 5.0],
    ];
    let b = [1.0, -2.0, 0.5, 3.0];
    let mut ax = [0.0; 4];
    for i in 0..4 {
        let mut s = 0.0;
        for j in 0..4 {
            s += a[i][j] * x[j];
        }
        ax[i] = s;
    }
    let mut value = 0.0;
    for i in 0..4 {
        value += x[i] * (0.5 * ax[i] - b[i]);
    }
    Evaluation::with_gradient(value, (0..4).map(|i| ax[i] - b[i]).collect())
}

fn concave2(x: &[f64]) -> Evaluation {
    let a = x[0];
    let b = x[1];
    let value = -(a * a) + b * b + 0.5 * a + 0.3 * b;
    Evaluation::with_gradient(value, vec![-2.0 * a + 0.5, 2.0 * b + 0.3])
}

fn function(name: &str) -> fn(&[f64]) -> Evaluation {
    match name {
        "quadratic2" => quadratic2,
        "rosenbrock2" => rosenbrock2,
        "coupled4" => coupled4,
        "concave2" => concave2,
        other => panic!("unknown fixture function {other}"),
    }
}

fn bounds_of(v: &Value) -> Option<Bounds> {
    let pairs: Vec<(Option<f64>, Option<f64>)> = v
        .as_array()?
        .iter()
        .map(|pair| (pair[0].as_f64(), pair[1].as_f64()))
        .collect();
    Some(Bounds::new(&pairs).expect("valid bounds"))
}

/// The fixture's SciPy options as `LbfgsB`, with SciPy's defaults where a case leaves
/// one out.
fn optimizer(case: &Value) -> LbfgsB {
    let options = &case["options"];
    let count = |key: &str, default: usize| {
        options
            .get(key)
            .map_or(default, |v| v.as_u64().expect("count") as usize)
    };
    LbfgsB {
        memory: count("maxcor", 10),
        max_iterations: count("maxiter", 15000),
        max_evaluations: count("maxfun", 15000),
        gradient_tolerance: options.get("gtol").map_or(1e-5, num),
        value_tolerance: options.get("ftol").map_or(2.220446049250313e-9, num),
        max_line_search_steps: count("maxls", 20),
        bounds: bounds_of(&case["bounds"]),
    }
}

type Call = (Vec<f64>, f64, Vec<f64>);

/// Runs `optimizer` on `f` from `start`, recording every point, value and gradient.
fn run(
    optimizer: &LbfgsB,
    f: fn(&[f64]) -> Evaluation,
    start: &[f64],
) -> (OptimizeResult, Vec<Call>) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let e = f(x);
        calls.push((x.to_vec(), e.value, e.gradient.clone().unwrap()));
        Ok(e)
    };
    let result = optimizer.minimize(&mut cost, start).expect("run succeeds");
    (result, calls)
}

#[test]
fn matches_scipy_lbfgsb() {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 8);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let start = floats(&case["start"]);
        let f = function(case["function"].as_str().expect("function"));
        let (result, calls) = run(&optimizer(case), f, &start);

        let path_tolerance = if name == LONG_PATH_CASE {
            LONG_PATH_TOLERANCE
        } else {
            TOLERANCE
        };
        let want = case["calls"].as_array().expect("calls");
        assert_eq!(calls.len(), want.len(), "{name}: evaluations");
        for (i, ((x, v, _), w)) in calls.iter().zip(want).enumerate() {
            let (wx, wv) = (floats(&w["x"]), num(&w["value"]));
            for (a, b) in x.iter().zip(&wx) {
                assert!(
                    close_within(*a, *b, path_tolerance),
                    "{name}: point {i}: {x:?} vs {wx:?}"
                );
            }
            assert!(
                close_within(*v, wv, path_tolerance),
                "{name}: value {i}: {v} vs {wv}"
            );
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
        let message = scipy["message"].as_str().unwrap();
        let reason = if message.contains("PROJECTED GRADIENT") {
            StopReason::GradientTolerance
        } else if message.contains("RELATIVE REDUCTION") {
            StopReason::ValueTolerance
        } else if message.contains("EVALUATIONS EXCEEDS LIMIT") {
            StopReason::MaxEvaluations
        } else {
            StopReason::MaxIterations
        };
        assert_eq!(result.reason, reason, "{name}");
        assert_eq!(result.converged, scipy["status"] == 0, "{name}");

        let iterates = case["iterates"].as_array().expect("iterates");
        assert_eq!(result.history.len(), iterates.len() + 1, "{name}: history");
        for (step, it) in result.history[1..].iter().zip(iterates) {
            assert!(
                close_within(step.value, num(&it["value"]), path_tolerance),
                "{name}: iterate value"
            );
        }
    }
}

/// A cost that fails outside the box: the run must never call it there.
fn boxed_run(f: fn(&[f64]) -> Evaluation, start: &[f64], pairs: &[(f64, f64)]) -> OptimizeResult {
    let bounds = Bounds::new(
        &pairs
            .iter()
            .map(|&(a, b)| (Some(a), Some(b)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cost = |x: &[f64]| -> Result<Evaluation, String> {
        for (xi, (lo, hi)) in x.iter().zip(pairs) {
            if xi < lo || xi > hi {
                return Err(format!("{x:?} is outside the box"));
            }
        }
        Ok(f(x))
    };
    LbfgsB {
        gradient_tolerance: 1e-10,
        value_tolerance: 0.0,
        bounds: Some(bounds),
        ..LbfgsB::default()
    }
    .minimize(&mut cost, start)
    .expect("never evaluated outside the box")
}

/// A box as `(lower, upper)` pairs.
type BoxPairs = &'static [(f64, f64)];

#[test]
fn reaches_bounded_quadratic_minima_inside_the_box() {
    // Inside: A⁻¹b = (32/15, −34/15). On the face y = −1: x = 1.5. In the corner (0.5, −1).
    let cases: [(BoxPairs, [f64; 2]); 3] = [
        (&[(-3.0, 3.0), (-3.0, 3.0)], [32.0 / 15.0, -34.0 / 15.0]),
        (&[(-3.0, 3.0), (-1.0, 3.0)], [1.5, -1.0]),
        (&[(-3.0, 0.5), (-1.0, 3.0)], [0.5, -1.0]),
    ];
    for (pairs, want) in cases {
        for start in [[0.0, 0.5], [-2.9, 2.9], [0.5, -1.0]] {
            if start
                .iter()
                .zip(pairs)
                .any(|(x, (lo, hi))| x < lo || x > hi)
            {
                continue;
            }
            let result = boxed_run(quadratic2, &start, pairs);
            // With `value_tolerance = 0` SciPy's relative-reduction test still stops on a
            // step that reduces nothing, so either tolerance may end the run; the
            // projected-gradient stop is pinned by the fixture cases.
            assert!(result.converged, "{result:?}");
            for (a, b) in result.x.iter().zip(want) {
                assert!(
                    (a - b).abs() < 1e-8,
                    "{pairs:?} from {start:?}: {:?}",
                    result.x
                );
            }
        }
    }
}

#[test]
fn rosenbrock_with_an_active_bound_stays_in_the_box() {
    let result = boxed_run(rosenbrock2, &[-1.2, 1.0], &[(-2.0, 0.8), (-2.0, 2.0)]);
    assert!(
        (result.x[0] - 0.8).abs() < 1e-8 && (result.x[1] - 0.64).abs() < 1e-6,
        "{result:?}"
    );
}

#[test]
fn is_deterministic() {
    let options = LbfgsB {
        memory: 3,
        ..LbfgsB::default()
    };
    let a = run(&options, rosenbrock2, &[-1.2, 1.0]);
    let b = run(&options, rosenbrock2, &[-1.2, 1.0]);
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
}

#[test]
fn a_value_only_cost_is_refused() {
    let mut calls = 0;
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        calls += 1;
        Ok(Evaluation::value_only(x[0] * x[0]))
    };
    let err = LbfgsB::default().minimize(&mut cost, &[1.0]).unwrap_err();
    assert!(matches!(err, OptimizeError::GradientRequired), "{err:?}");
    assert_eq!(calls, 1);
}

#[test]
fn a_start_outside_the_box_and_bad_options_are_refused() {
    let box2 = Bounds::new(&[(Some(-1.0), Some(1.0)), (None, Some(0.0))]).unwrap();
    let bad = [
        (
            LbfgsB {
                bounds: Some(box2.clone()),
                ..LbfgsB::default()
            },
            vec![0.0, 0.5],
        ),
        (
            LbfgsB {
                bounds: Some(box2),
                ..LbfgsB::default()
            },
            vec![0.0, 0.0, 0.0],
        ),
        (
            LbfgsB {
                memory: 0,
                ..LbfgsB::default()
            },
            vec![0.0, 0.0],
        ),
        (
            LbfgsB {
                max_line_search_steps: 0,
                ..LbfgsB::default()
            },
            vec![0.0, 0.0],
        ),
        (
            LbfgsB {
                gradient_tolerance: -1.0,
                ..LbfgsB::default()
            },
            vec![0.0, 0.0],
        ),
        (
            LbfgsB {
                value_tolerance: f64::NAN,
                ..LbfgsB::default()
            },
            vec![0.0, 0.0],
        ),
    ];
    for (options, start) in bad {
        let mut calls = 0;
        let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
            calls += 1;
            Ok(quadratic2(x))
        };
        let err = options.minimize(&mut cost, &start).unwrap_err();
        assert!(
            matches!(err, OptimizeError::InvalidOptions(_)),
            "{options:?}: {err:?}"
        );
        assert_eq!(calls, 0);
    }
}
