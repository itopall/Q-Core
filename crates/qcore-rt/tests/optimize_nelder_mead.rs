//! Nelder–Mead tests (`docs/optimizer-extensions.md`, D2 and D6): every case of
//! `fixtures/scipy/nelder_mead.json` (from `tools/gen_scipy_fixtures.py`), an analytic
//! adaptive run in ten dimensions, and the evaluation limit's departure from SciPy.

use qcore_rt::optimize::{
    Bounds, Evaluation, NelderMead, OptimizeError, OptimizeResult, Optimizer, Simplex, StopReason,
};
use serde_json::Value;
use std::convert::Infallible;

const TOLERANCE: f64 = 1e-12;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/nelder_mead.json"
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

fn matrix(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().expect("array").iter().map(floats).collect()
}

// The cost functions of `tools/gen_scipy_fixtures.py`, in the same order of operations.

fn quadratic2(x: &[f64]) -> f64 {
    let a = x[0] - 1.0;
    let b = x[1] + 2.0;
    a * a + 4.0 * (b * b) + x[0] * x[1]
}

fn quadratic4(x: &[f64]) -> f64 {
    let c = [1.0, 2.0, 5.0, 10.0];
    let t = [1.0, -1.0, 0.5, 2.0];
    let mut value = 0.0;
    for i in 0..4 {
        let d = x[i] - t[i];
        value += c[i] * (d * d);
    }
    value
}

fn rosenbrock2(x: &[f64]) -> f64 {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    100.0 * (a * a) + b * b
}

fn rosenbrock3(x: &[f64]) -> f64 {
    let mut value = 0.0;
    for i in 0..2 {
        let a = x[i + 1] - x[i] * x[i];
        let b = 1.0 - x[i];
        value += 100.0 * (a * a) + b * b;
    }
    value
}

fn outside_box2(x: &[f64]) -> f64 {
    let a = x[0] - 2.0;
    let b = x[1] + 3.0;
    a * a + 3.0 * (b * b)
}

fn function(name: &str) -> fn(&[f64]) -> f64 {
    match name {
        "quadratic2" => quadratic2,
        "quadratic4" => quadratic4,
        "rosenbrock2" => rosenbrock2,
        "rosenbrock3" => rosenbrock3,
        "outside_box2" => outside_box2,
        other => panic!("unknown fixture function {other}"),
    }
}

/// The fixture's SciPy options as a `NelderMead`.
fn options(case: &Value) -> NelderMead {
    let o = &case["options"];
    let mut nm = NelderMead::default();
    if let Some(v) = o.get("xatol") {
        nm.xatol = v.as_f64().unwrap();
    }
    if let Some(v) = o.get("fatol") {
        nm.fatol = v.as_f64().unwrap();
    }
    if let Some(v) = o.get("adaptive") {
        nm.adaptive = v.as_bool().unwrap();
    }
    // SciPy's `nit` starts at 1: `maxiter = m` allows `m − 1` updates.
    if let Some(v) = o.get("maxiter") {
        nm.max_iterations = Some(v.as_u64().unwrap() as usize - 1);
    }
    if let Some(v) = o.get("maxfev") {
        nm.max_evaluations = Some(v.as_u64().unwrap() as usize);
    }
    if let Some(v) = o.get("initial_simplex") {
        nm.initial_simplex = Some(matrix(v));
    }
    if let Some(pairs) = case["bounds"].as_array() {
        let pairs: Vec<(Option<f64>, Option<f64>)> = pairs
            .iter()
            .map(|p| (p[0].as_f64(), p[1].as_f64()))
            .collect();
        nm.bounds = Some(Bounds::new(&pairs).unwrap());
    }
    nm
}

/// Runs `nm` on `f`, recording every evaluated point and value.
fn traced(
    nm: &NelderMead,
    f: impl Fn(&[f64]) -> f64,
    start: &[f64],
) -> (OptimizeResult, Simplex, Vec<(Vec<f64>, f64)>) {
    let mut trace = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let value = f(x);
        trace.push((x.to_vec(), value));
        Ok(Evaluation::value_only(value))
    };
    let (result, simplex) = nm.minimize_with_simplex(&mut cost, start).unwrap();
    (result, simplex, trace)
}

fn assert_close(what: &str, got: f64, want: f64, worst: &mut f64) {
    let d = (got - want).abs();
    *worst = worst.max(d);
    assert!(
        d <= TOLERANCE,
        "{what}: {got} vs SciPy {want} (|Δ| = {d:e})"
    );
}

fn assert_vec_close(what: &str, got: &[f64], want: &[f64], worst: &mut f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_close(&format!("{what}[{i}]"), *g, *w, worst);
    }
}

#[test]
fn every_scipy_case_matches() {
    let fixture = load();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 11);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let f = function(case["function"].as_str().unwrap());
        let nm = options(case);
        let start = floats(&case["start"]);
        let (result, simplex, trace) = traced(&nm, f, &start);
        let mut worst = 0.0f64;

        let expected = case["evaluations"].as_array().unwrap();
        assert_eq!(trace.len(), expected.len(), "{name}: evaluation count");
        for (k, ((x, value), e)) in trace.iter().zip(expected).enumerate() {
            assert_vec_close(
                &format!("{name}: point {k}"),
                x,
                &floats(&e["x"]),
                &mut worst,
            );
            assert_close(
                &format!("{name}: value {k}"),
                *value,
                e["value"].as_f64().unwrap(),
                &mut worst,
            );
        }
        let nit = case["nit"].as_u64().unwrap() as usize;
        assert_eq!(result.iterations, nit - 1, "{name}: iterations");
        assert_eq!(
            result.evaluations,
            case["nfev"].as_u64().unwrap() as usize,
            "{name}: evaluations"
        );
        let reason = match case["status"].as_u64().unwrap() {
            0 => StopReason::SimplexTolerance,
            1 => StopReason::MaxEvaluations,
            2 => StopReason::MaxIterations,
            s => panic!("{name}: unknown status {s}"),
        };
        assert_eq!(result.reason, reason, "{name}: reason");
        assert_eq!(result.converged, reason == StopReason::SimplexTolerance);
        assert_vec_close(
            &format!("{name}: x"),
            &result.x,
            &floats(&case["x"]),
            &mut worst,
        );
        assert_close(
            &format!("{name}: value"),
            result.value,
            case["fun"].as_f64().unwrap(),
            &mut worst,
        );
        let vertices = matrix(&case["final_simplex"]);
        assert_eq!(
            simplex.vertices.len(),
            vertices.len(),
            "{name}: simplex size"
        );
        for (j, (got, want)) in simplex.vertices.iter().zip(&vertices).enumerate() {
            assert_vec_close(&format!("{name}: vertex {j}"), got, want, &mut worst);
        }
        assert_vec_close(
            &format!("{name}: simplex values"),
            &simplex.values,
            &floats(&case["final_values"]),
            &mut worst,
        );
        // History: the initial simplex, then one entry per update, each its best value.
        assert_eq!(
            result.history.len(),
            result.iterations + 1,
            "{name}: history"
        );
        for (k, step) in result.history.iter().enumerate() {
            assert_eq!(step.iteration, k);
            assert_eq!(step.gradient_norm, None);
        }
        assert_eq!(result.history.last().unwrap().value, result.value);
        println!("{name}: largest deviation from SciPy {worst:e}");
    }
}

/// `Σ c_i (x_i − t_i)²` in ten dimensions, minimum at `t`.
fn quadratic10(x: &[f64]) -> f64 {
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let d = v - (i as f64 * 0.3 - 1.0);
            (1.0 + i as f64) * d * d
        })
        .sum()
}

#[test]
fn adaptive_reaches_a_ten_dimensional_minimum() {
    let nm = NelderMead {
        adaptive: true,
        xatol: 1e-8,
        fatol: 1e-12,
        max_evaluations: Some(50_000),
        ..NelderMead::default()
    };
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        Ok(Evaluation::value_only(quadratic10(x)))
    };
    let result = nm.minimize(&mut cost, &[0.5; 10]).unwrap();
    assert_eq!(result.reason, StopReason::SimplexTolerance);
    assert!(result.converged);
    for (i, v) in result.x.iter().enumerate() {
        let target = i as f64 * 0.3 - 1.0;
        assert!((v - target).abs() < 1e-4, "x[{i}] = {v}, minimum {target}");
    }
}

/// A cost that is 0, 1 and 2 at the three vertices of a given simplex and 10 anywhere
/// else, so the first update rejects the reflection and the inside contraction and
/// shrinks.
fn plateau(x: &[f64]) -> f64 {
    match x {
        [a, b] if *a == 0.0 && *b == 0.0 => 0.0,
        [a, b] if *a == 1.0 && *b == 0.0 => 1.0,
        [a, b] if *a == 0.0 && *b == 1.0 => 2.0,
        _ => 10.0,
    }
}

#[test]
fn evaluation_limit_mid_shrink_leaves_a_consistent_simplex() {
    let simplex = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]];
    let unlimited = NelderMead {
        initial_simplex: Some(simplex.clone()),
        max_iterations: Some(1),
        ..NelderMead::default()
    };
    let (_, _, trace) = traced(&unlimited, plateau, &[0.0, 0.0]);
    // Three vertices, reflection, inside contraction, two shrink vertices.
    assert_eq!(trace.len(), 7);
    assert_eq!(trace[5].0, vec![0.5, 0.0]);
    assert_eq!(trace[6].0, vec![0.0, 0.5]);

    // Stop between the two shrink evaluations: SciPy would report vertex (0, 0.5) with
    // the stale value 2.0; Q-Core keeps (0, 1) with its own value.
    let limited = NelderMead {
        max_evaluations: Some(6),
        max_iterations: None,
        ..unlimited
    };
    let (result, simplex, trace) = traced(&limited, plateau, &[0.0, 0.0]);
    assert_eq!(trace.len(), 6);
    assert_eq!(result.evaluations, 6);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.reason, StopReason::MaxEvaluations);
    assert!(!result.converged);
    assert_eq!(
        simplex.vertices,
        vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.0]]
    );
    assert_eq!(simplex.values, vec![0.0, 2.0, 10.0]);
    assert_eq!((result.x.clone(), result.value), (vec![0.0, 0.0], 0.0));
    assert_eq!(result.history.len(), 1);
}

#[test]
fn every_evaluation_limit_leaves_a_consistent_simplex() {
    let full = NelderMead {
        xatol: 1e-8,
        fatol: 1e-8,
        ..NelderMead::default()
    };
    let (_, _, full_trace) = traced(&full, rosenbrock2, &[-1.2, 1.0]);
    for limit in 3..full_trace.len() {
        let nm = NelderMead {
            max_evaluations: Some(limit),
            ..full.clone()
        };
        let (result, simplex, trace) = traced(&nm, rosenbrock2, &[-1.2, 1.0]);
        assert_eq!(result.reason, StopReason::MaxEvaluations, "limit {limit}");
        assert_eq!(trace.len(), limit);
        assert_eq!(
            trace[..],
            full_trace[..limit],
            "limit {limit}: same evaluations"
        );
        for (v, &f) in simplex.vertices.iter().zip(&simplex.values) {
            assert_eq!(rosenbrock2(v), f, "limit {limit}: stale vertex value");
        }
        assert!(simplex.values.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(
            (&result.x, result.value),
            (&simplex.vertices[0], simplex.values[0])
        );
    }
}

fn linear(x: &[f64]) -> Result<Evaluation, Infallible> {
    Ok(Evaluation::value_only(-x[0] - x[1]))
}

#[test]
fn default_limits_follow_scipy() {
    // Unbounded below, so only the 200·n evaluation limit stops it. SciPy 1.15.3 on
    // this cost: nit 200, nfev 400, status 1 (maxfev).
    let r = NelderMead::default()
        .minimize(&mut linear, &[0.0, 0.0])
        .unwrap();
    assert_eq!(r.reason, StopReason::MaxEvaluations);
    assert_eq!(r.evaluations, 400);
    assert_eq!(r.iterations, 199);

    // An iteration limit alone leaves evaluations unlimited. SciPy with maxiter 251:
    // nit 251, nfev 501, status 2 (maxiter).
    let r = NelderMead {
        max_iterations: Some(250),
        ..NelderMead::default()
    }
    .minimize(&mut linear, &[0.0, 0.0])
    .unwrap();
    assert_eq!(r.reason, StopReason::MaxIterations);
    assert_eq!(r.iterations, 250);
    assert_eq!(r.evaluations, 501);
    assert!(!r.converged);
}

#[test]
fn a_gradient_is_ignored() {
    let mut with_gradient = |x: &[f64]| -> Result<Evaluation, Infallible> {
        Ok(Evaluation::with_gradient(rosenbrock2(x), vec![f64::NAN]))
    };
    let mut value_only = |x: &[f64]| -> Result<Evaluation, Infallible> {
        Ok(Evaluation::value_only(rosenbrock2(x)))
    };
    let nm = NelderMead::default();
    assert_eq!(
        nm.minimize(&mut with_gradient, &[-1.2, 1.0]).unwrap(),
        nm.minimize(&mut value_only, &[-1.2, 1.0]).unwrap()
    );
}

#[test]
fn every_evaluated_point_stays_in_the_box() {
    let bounds = Bounds::new(&[(Some(-1.0), Some(1.0)), (None, Some(0.5))]).unwrap();
    let nm = NelderMead {
        bounds: Some(bounds),
        xatol: 1e-10,
        fatol: 1e-10,
        ..NelderMead::default()
    };
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        assert!(
            (-1.0..=1.0).contains(&x[0]) && x[1] <= 0.5,
            "{x:?} left the box"
        );
        Ok(Evaluation::value_only(outside_box2(&[
            x[0] + 4.0,
            x[1] - 4.0,
        ])))
    };
    // Minimum of the shifted cost at (−2, 1), clipped to the corner (−1, 0.5).
    let r = nm.minimize(&mut cost, &[0.9, 0.45]).unwrap();
    assert!(
        (r.x[0] + 1.0).abs() < 1e-8 && (r.x[1] - 0.5).abs() < 1e-8,
        "{:?}",
        r.x
    );
}

fn invalid<T: std::fmt::Debug>(r: Result<T, OptimizeError<Infallible>>) -> String {
    match r {
        Err(OptimizeError::InvalidOptions(m)) => m,
        other => panic!("expected InvalidOptions, got {other:?}"),
    }
}

#[test]
fn invalid_options_are_errors() {
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        Ok(Evaluation::value_only(rosenbrock2(x)))
    };
    let start = [0.0, 0.0];
    let run = |nm: NelderMead, cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, Infallible>| {
        nm.minimize(cost, &start)
    };
    let m = invalid(run(
        NelderMead {
            max_evaluations: Some(2),
            ..NelderMead::default()
        },
        &mut cost,
    ));
    assert!(m.contains("max_evaluations"), "{m}");
    let m = invalid(run(
        NelderMead {
            initial_simplex: Some(vec![vec![0.0, 0.0], vec![1.0, 0.0]]),
            ..NelderMead::default()
        },
        &mut cost,
    ));
    assert!(m.contains("initial_simplex"), "{m}");
    let m = invalid(run(
        NelderMead {
            xatol: -1.0,
            ..NelderMead::default()
        },
        &mut cost,
    ));
    assert!(m.contains("xatol"), "{m}");
    let m = invalid(run(
        NelderMead {
            bounds: Some(Bounds::new(&[(Some(0.5), None), (None, None)]).unwrap()),
            ..NelderMead::default()
        },
        &mut cost,
    ));
    assert!(m.contains("outside bounds"), "{m}");
    assert!(matches!(
        run(
            NelderMead {
                initial_simplex: Some(vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, f64::NAN]]),
                ..NelderMead::default()
            },
            &mut cost,
        ),
        Err(OptimizeError::NonFinite)
    ));
}

#[test]
fn an_expansion_that_only_ties_the_reflection_is_rejected() {
    // Flat below −1e-4: reflection (−2.5e-4) and expansion (−5e-4) both cost −1e-4.
    // SciPy 1.15.3 (maxiter 2) keeps the reflection: final simplex [[−0.00025], [0]].
    let nm = NelderMead {
        max_iterations: Some(1),
        ..NelderMead::default()
    };
    let (result, simplex, trace) = traced(&nm, |x| x[0].max(-1e-4), &[0.0]);
    let points: Vec<f64> = trace.iter().map(|(x, _)| x[0]).collect();
    assert_eq!(points, vec![0.0, 0.00025, -0.00025, -0.0005]);
    assert_eq!(result.iterations, 1);
    assert_eq!(simplex.vertices, vec![vec![-0.00025], vec![0.0]]);
    assert_eq!(simplex.values, vec![-1e-4, 0.0]);
}

#[test]
fn tied_vertices_keep_their_order() {
    // f = x₀ in 30 dimensions: every initial vertex but vertex 1 ties with vertex 0, so
    // a stable sort leaves them in vertex order with vertex 1 last. Thirty-one entries
    // are enough for an unstable sort to reorder ties (small ones sort by insertion).
    let n = 30;
    let start = vec![1.0; n];
    let nm = NelderMead {
        max_iterations: Some(0),
        ..NelderMead::default()
    };
    let (result, simplex, _) = traced(&nm, |x| x[0], &start);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.reason, StopReason::MaxIterations);
    let mut expected = vec![start.clone()];
    for k in (1..n).chain([0]) {
        let mut v = start.clone();
        v[k] *= 1.0 + 0.05;
        expected.push(v);
    }
    assert_eq!(simplex.vertices, expected);
}
