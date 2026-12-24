//! CMA-ES (M30, `docs/cma-es.md` D1–D6): whole runs of the public API against the
//! reference of `tools/gen_scipy_fixtures.py` (`fixtures/scipy/cma_es.json`), plus the
//! analytic, bounds, termination, accounting and error tests of the design. The state of
//! every generation is compared in the module's own tests.

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Bounds, CmaEs, Evaluation, OptimizeError, OptimizeResult, Optimizer, Request, StopReason,
};
use serde_json::Value;
use std::convert::Infallible;

/// Whole runs against the reference (D6).
const TOLERANCE: f64 = 1e-10;

type Function = fn(&[f64]) -> f64;

fn num(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(num).collect()
}

/// The largest difference of two entries; NaN counts as infinite.
fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| {
        let d = (x - y).abs();
        if d.is_nan() {
            f64::INFINITY
        } else {
            f64::max(m, d)
        }
    })
}

// The generator's costs, in its order of operations.

fn sphere(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |sum, v| sum + v * v)
}

fn ellipsoid2(x: &[f64]) -> f64 {
    x[0] * x[0] + 1e4 * (x[1] * x[1])
}

fn ellipsoid5(x: &[f64]) -> f64 {
    let c = [1.0, 10.0, 1e2, 1e3, 1e4];
    c.iter().zip(x).fold(0.0, |sum, (c, v)| sum + c * (v * v))
}

fn rosenbrock(x: &[f64]) -> f64 {
    x.windows(2).fold(0.0, |sum, w| {
        let a = w[1] - w[0] * w[0];
        let b = 1.0 - w[0];
        sum + (100.0 * (a * a) + b * b)
    })
}

/// `Σ (x_i − 2)² − 1`: 0 at the corner (1, …, 1) of the box `[−1, 1]ᴾ`.
fn corner(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |sum, v| sum + (1.0 - v) * (3.0 - v))
}

fn function(name: &str) -> Function {
    match name {
        "sphere" => sphere,
        "ellipsoid2" => ellipsoid2,
        "ellipsoid5" => ellipsoid5,
        "rosenbrock2" | "rosenbrock5" => rosenbrock,
        "corner" => corner,
        other => panic!("unknown fixture function {other}"),
    }
}

/// Name, optimizer, cost, start and minimum.
type Problem<'a> = (&'a str, &'a CmaEs, Function, &'a [f64], &'a [f64]);
type Calls = Vec<(Vec<f64>, f64)>;

/// Runs `optimizer` on `f`, recording every point and value in call order.
fn run(optimizer: &CmaEs, f: impl Fn(&[f64]) -> f64, start: &[f64]) -> (OptimizeResult, Calls) {
    let mut calls = Vec::new();
    let mut cost = |x: &[f64]| -> Result<Evaluation, Infallible> {
        let value = f(x);
        calls.push((x.to_vec(), value));
        Ok(Evaluation::value_only(value))
    };
    let result = optimizer.minimize(&mut cost, start).expect("run succeeds");
    (result, calls)
}

fn cube(n: usize, low: f64, high: f64) -> Option<Bounds> {
    Some(Bounds::new(&vec![(Some(low), Some(high)); n]).unwrap())
}

/// The first call with the lowest value.
fn best(calls: &Calls) -> &(Vec<f64>, f64) {
    calls
        .iter()
        .reduce(|a, b| if b.1 < a.1 { b } else { a })
        .expect("at least one call")
}

#[test]
fn runs_follow_the_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/cma_es.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixture: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let options = &case["options"];
        let count = |v: &Value| v.as_u64().expect("count") as usize;
        let bounds = options["bounds"].as_array().map(|pairs| {
            let pair = |p: &Value| (p[0].as_f64(), p[1].as_f64());
            Bounds::new(&pairs.iter().map(pair).collect::<Vec<_>>()).expect("fixture bounds")
        });
        let population = count(&options["population"]);
        let optimizer = CmaEs {
            initial_step: num(&options["initial_step"]),
            population: Some(population),
            max_evaluations: Some(count(&options["max_evaluations"])),
            value_tolerance: num(&options["value_tolerance"]),
            step_tolerance: num(&options["step_tolerance"]),
            seed: options["seed"].as_u64().expect("seed"),
            return_mean: false,
            bounds,
        };
        let f = function(case["function"].as_str().expect("function"));
        let (result, calls) = run(&optimizer, f, &floats(&case["start"]));

        assert_eq!(result.evaluations, count(&case["evaluations"]), "{name}");
        assert_eq!(result.iterations, count(&case["iterations"]), "{name}");
        assert_eq!(calls.len(), result.evaluations, "{name}");
        assert_eq!(format!("{:?}", result.reason), case["reason"], "{name}");
        let off = distance(&result.x, &floats(&case["x"]));
        assert!(off <= TOLERANCE, "{name}: x off by {off:e}");
        assert!((result.value - num(&case["fun"])).abs() <= TOLERANCE);

        assert_eq!(calls[0].0, floats(&case["start"]), "{name}");
        assert!((calls[0].1 - num(&case["start_value"])).abs() <= TOLERANCE);
        let generations = case["generations"].as_array().expect("generations");
        assert_eq!(generations.len(), result.iterations, "{name}");
        for (k, (g, chunk)) in generations
            .iter()
            .zip(calls[1..].chunks(population))
            .enumerate()
        {
            for (raw, (x, _)) in g["points"].as_array().unwrap().iter().zip(chunk) {
                // The file has the points before clipping.
                let mut point = floats(raw);
                if let Some(b) = &optimizer.bounds {
                    for ((v, lo), hi) in point.iter_mut().zip(b.lower()).zip(b.upper()) {
                        *v = v.clamp(*lo, *hi);
                    }
                }
                let off = distance(x, &point);
                assert!(off <= TOLERANCE, "{name}, generation {k}: off by {off:e}");
            }
        }
    }
}

#[test]
fn analytic_minima() {
    let quadratic: Function = |x| {
        let (a, b) = (x[0] - 1.0, x[1] + 2.0);
        a * a + 4.0 * (b * b) + a * b - 3.0
    };
    // Over the box [−1, 1]³ the minimum of (x_0 − 2)² + (x_1 − 0.3)² + (x_2 + 0.4)² is on
    // the face x_0 = 1.
    let face: Function = |x| {
        let (a, b, c) = (x[0] - 2.0, x[1] - 0.3, x[2] + 0.4);
        a * a + b * b + c * c
    };
    for seed in 0..5 {
        let free = CmaEs {
            seed,
            ..CmaEs::default()
        };
        let boxed = CmaEs {
            bounds: cube(3, -1.0, 1.0),
            ..free.clone()
        };
        let runs: [Problem; 5] = [
            ("quadratic", &free, quadratic, &[0.3, 0.4], &[1.0, -2.0]),
            ("rosenbrock", &free, rosenbrock, &[-1.2, 1.0], &[1.0, 1.0]),
            ("face", &boxed, face, &[0.0; 3], &[1.0, 0.3, -0.4]),
            ("corner", &boxed, corner, &[0.0; 3], &[1.0; 3]),
            (
                "rosenbrock, corner",
                &boxed,
                rosenbrock,
                &[-0.5, 0.5, 0.0],
                &[1.0; 3],
            ),
        ];
        for (name, optimizer, f, start, minimum) in runs {
            let (result, _) = run(optimizer, f, start);
            let off = distance(&result.x, minimum);
            assert!(off <= 1e-6, "{name}, seed {seed}: off by {off:e}");
            assert!(result.converged, "{name}, seed {seed}: {:?}", result.reason);
        }
    }
}

/// The exact VQE run of D8.
#[test]
fn vqe_reaches_the_ground_energy() {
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
    let energy = |x: &[f64]| qcore_rt::expectation(&ansatz.bind(x).unwrap(), &h).expect("energy");
    for seed in 0..8 {
        let optimizer = CmaEs {
            seed,
            bounds: cube(4, -pi, pi),
            ..CmaEs::default()
        };
        let (result, calls) = run(&optimizer, energy, &[0.5, -0.5, 0.5, -0.5]);
        let off = (result.value + 2.0f64.sqrt()).abs();
        assert!(off <= 1e-6, "seed {seed}: off by {off:e}");
        assert!(result.converged, "seed {seed}: {:?}", result.reason);
        assert!(calls.iter().all(|(x, _)| x.iter().all(|v| v.abs() <= pi)));
    }
}

#[test]
fn no_evaluation_leaves_the_box() {
    // The minimum lies outside the box, one side is open and one parameter is fixed.
    let bounds = Bounds::new(&[
        (Some(-0.25), Some(0.5)),
        (None, Some(0.75)),
        (Some(0.1), Some(0.1)),
    ])
    .unwrap();
    let f: Function = |x| sphere(&[x[0] - 3.0, x[1] - 3.0, x[2] - 3.0]);
    for return_mean in [false, true] {
        let optimizer = CmaEs {
            return_mean,
            bounds: Some(bounds.clone()),
            ..CmaEs::default()
        };
        let (result, calls) = run(&optimizer, f, &[0.0, 0.0, 0.1]);
        let mut clipped = 0;
        for (x, _) in &calls {
            for ((v, lo), hi) in x.iter().zip(bounds.lower()).zip(bounds.upper()) {
                assert!(lo <= v && v <= hi, "{x:?}");
            }
            clipped += usize::from(x[0] == 0.5 && x[1] == 0.75);
        }
        assert!(clipped > 0);
        assert!(distance(&result.x, &[0.5, 0.75, 0.1]) <= 1e-6);
        assert!(result.converged, "{:?}", result.reason);
    }
}

#[test]
fn bounds_that_are_never_reached_change_nothing() {
    let free = CmaEs::default();
    let boxed = CmaEs {
        bounds: cube(2, -1e3, 1e3),
        ..CmaEs::default()
    };
    // `PartialEq` on finite numbers other than ±0 is equality of bits.
    let expected = run(&free, rosenbrock, &[-1.2, 1.0]);
    assert_eq!(run(&boxed, rosenbrock, &[-1.2, 1.0]), expected);
}

#[test]
fn a_flat_cost_ends_after_a_full_window() {
    for (n, window) in [(1, 10 + 8), (2, 10 + 10), (4, 10 + 15)] {
        let (result, _) = run(&CmaEs::default(), |_| 2.5, &vec![0.0; n]);
        assert_eq!(result.reason, StopReason::ValueTolerance);
        assert!(result.converged);
        assert_eq!(result.iterations, window, "P = {n}");
        // Nothing is better than the start.
        assert_eq!((result.x, result.value), (vec![0.0; n], 2.5));
    }
}

#[test]
fn value_tolerance_bounds_the_recent_costs() {
    let tolerance = 1e-3;
    let optimizer = CmaEs {
        value_tolerance: tolerance,
        ..CmaEs::default()
    };
    let (result, calls) = run(&optimizer, sphere, &[1.5, -0.8]);
    assert_eq!(result.reason, StopReason::ValueTolerance);
    let (population, window) = (6, 20);
    // The spread of the test after generation `g`, from the calls and the history.
    let spread = |g: usize| {
        let costs = calls[1 + (g - 1) * population..][..population].iter();
        let recent = result.history[g + 1 - window..=g].iter().map(|s| s.value);
        let (low, high) = costs
            .map(|c| c.1)
            .chain(recent)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                (l.min(v), h.max(v))
            });
        high - low
    };
    let last = result.iterations;
    assert!(spread(last) <= tolerance);
    for g in window..last {
        assert!(spread(g) > tolerance, "generation {g} should have ended it");
    }
}

#[test]
fn step_tolerance_ends_a_run() {
    let with = |step_tolerance: f64| CmaEs {
        value_tolerance: 0.0,
        step_tolerance,
        ..CmaEs::default()
    };
    let (coarse, _) = run(&with(1e-2), sphere, &[1.5, -0.8]);
    let (fine, _) = run(&with(1e-6), sphere, &[1.5, -0.8]);
    for (result, tolerance) in [(&coarse, 1e-2), (&fine, 1e-6)] {
        assert_eq!(result.reason, StopReason::StepTolerance);
        assert!(result.converged);
        assert!(distance(&result.x, &[0.0, 0.0]) <= 10.0 * tolerance);
    }
    assert!(coarse.iterations < fine.iterations);
}

#[test]
fn an_ill_conditioned_covariance_ends_a_run() {
    let optimizer = CmaEs {
        value_tolerance: 0.0,
        step_tolerance: 0.0,
        ..CmaEs::default()
    };
    let needle: Function = |x| x[0] * x[0] + 1e18 * (x[1] * x[1]);
    let (result, _) = run(&optimizer, needle, &[1.0, 1.0]);
    assert_eq!(result.reason, StopReason::RoundingErrors);
    assert!(!result.converged);
}

#[test]
fn a_cost_without_a_minimum_diverges() {
    let optimizer = CmaEs::default();
    let (result, calls) = run(&optimizer, |x| x[0], &[0.0, 0.0]);
    assert_eq!(result.reason, StopReason::Diverged);
    assert!(!result.converged);
    // It ends early: the step grew to 1e4 · initial_step, not to infinity.
    assert!(result.iterations < 200, "{}", result.iterations);
    assert_eq!(result.value, best(&calls).1);
    assert!(result.value < -1e3 && result.value > -1e6);
}

#[test]
fn max_evaluations_is_never_passed() {
    let population = 6;
    for return_mean in [false, true] {
        let extra = usize::from(return_mean);
        for max_evaluations in population + 1 + extra..40 {
            let optimizer = CmaEs {
                max_evaluations: Some(max_evaluations),
                return_mean,
                ..CmaEs::default()
            };
            let (result, calls) = run(&optimizer, rosenbrock, &[-1.2, 1.0]);
            assert_eq!(result.reason, StopReason::MaxEvaluations);
            assert!(!result.converged);
            assert_eq!(result.evaluations, calls.len());
            // As many generations as fit.
            assert_eq!(
                result.iterations,
                (max_evaluations - 1 - extra) / population
            );
            assert_eq!(
                result.evaluations,
                1 + population * result.iterations + extra
            );
        }
    }
}

#[test]
fn the_best_evaluated_point_is_returned() {
    for seed in 0..5 {
        let optimizer = CmaEs {
            max_evaluations: Some(100),
            seed,
            ..CmaEs::default()
        };
        for start in [[-1.2, 1.0], [1.0, 1.0]] {
            let (result, calls) = run(&optimizer, rosenbrock, &start);
            assert_eq!((&result.x, result.value), {
                let (x, value) = best(&calls);
                (x, *value)
            });
            assert!(result.value <= rosenbrock(&start));
        }
        // From the minimum the run cannot improve: the start itself is returned.
        assert_eq!(run(&optimizer, rosenbrock, &[1.0, 1.0]).0.x, [1.0, 1.0]);
    }
}

#[test]
fn return_mean_adds_one_evaluation_at_the_mean() {
    let plain = CmaEs {
        bounds: cube(3, -1.0, 1.0),
        ..CmaEs::default()
    };
    let with_mean = CmaEs {
        return_mean: true,
        ..plain.clone()
    };
    let start = [0.2, -0.3, 0.1];
    let (a, a_calls) = run(&plain, corner, &start);
    let (b, b_calls) = run(&with_mean, corner, &start);
    assert_eq!(b.evaluations, a.evaluations + 1);
    assert_eq!(b_calls[..a_calls.len()], a_calls[..]);
    let (x, value) = b_calls.last().unwrap();
    assert_eq!((&b.x, b.value), (x, *value));
    assert_eq!((b.iterations, b.reason), (a.iterations, a.reason));
    assert_eq!(b.history, a.history);

    // Cut short, the mean is not a point that was drawn.
    let short = CmaEs {
        max_evaluations: Some(60),
        return_mean: true,
        ..CmaEs::default()
    };
    let (result, calls) = run(&short, rosenbrock, &[-1.2, 1.0]);
    let (last, drawn) = calls.split_last().unwrap();
    assert_eq!((&result.x, result.value), (&last.0, last.1));
    assert!(drawn.iter().all(|(x, _)| *x != result.x));
}

#[test]
fn accounting_and_requests() {
    let optimizer = CmaEs {
        max_evaluations: Some(100),
        return_mean: true,
        ..CmaEs::default()
    };
    let mut values = Vec::new();
    let mut cost = |x: &[f64], request: &Request| -> Result<Evaluation, Infallible> {
        assert_eq!(*request, Request::value());
        values.push(rosenbrock(x));
        // A gradient nobody asked for is ignored, even a wrong one.
        let e = Evaluation::with_gradient(rosenbrock(x), vec![f64::NAN]);
        Ok(e.with_shots(values.len() as u64))
    };
    let result = optimizer
        .minimize_requested(&mut cost, &[-1.2, 1.0])
        .unwrap();
    let n = values.len();
    assert_eq!(result.evaluations, n);
    assert_eq!(result.iterations, 16);
    assert_eq!(n, 1 + 6 * 16 + 1);
    assert_eq!(result.shots, Some((n * (n + 1) / 2) as u64));
    assert_eq!(result.max_violation, None);

    assert_eq!(result.history.len(), result.iterations + 1);
    assert_eq!(result.history[0].value, values[0]);
    for (k, step) in result.history.iter().enumerate() {
        assert_eq!(step.iteration, k);
        assert_eq!(step.gradient_norm, None);
        let calls = 1 + 6 * k;
        assert_eq!(step.shots, Some((calls * (calls + 1) / 2) as u64));
        if k > 0 {
            let generation = &values[calls - 6..calls];
            let lowest = generation.iter().copied().fold(f64::INFINITY, f64::min);
            assert_eq!(step.value, lowest, "generation {k}");
        }
    }
}

#[test]
fn the_seed_decides_the_run() {
    let seeded = |seed: u64| CmaEs {
        seed,
        ..CmaEs::default()
    };
    let bits = |calls: Calls| -> Vec<u64> {
        let all = calls
            .into_iter()
            .flat_map(|(x, v)| x.into_iter().chain([v]));
        all.map(f64::to_bits).collect()
    };
    let start = [-1.2, 1.0];
    let (first, first_calls) = run(&seeded(3), rosenbrock, &start);
    let (again, again_calls) = run(&seeded(3).clone(), rosenbrock, &start);
    assert_eq!(first, again);
    assert_eq!(bits(first_calls.clone()), bits(again_calls));
    let (_, other_calls) = run(&seeded(4), rosenbrock, &start);
    assert_ne!(first_calls[1], other_calls[1]);
}

fn error(optimizer: &CmaEs, start: &[f64]) -> OptimizeError<Infallible> {
    let mut cost = |x: &[f64]| Ok(Evaluation::value_only(sphere(x)));
    optimizer.minimize(&mut cost, start).expect_err("it fails")
}

#[test]
fn options_out_of_range_are_refused() {
    let default = CmaEs::default;
    let mut refused = Vec::new();
    for initial_step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        refused.push(CmaEs {
            initial_step,
            ..default()
        });
    }
    for tolerance in [-1e-9, f64::NAN, f64::INFINITY] {
        refused.push(CmaEs {
            value_tolerance: tolerance,
            ..default()
        });
        refused.push(CmaEs {
            step_tolerance: tolerance,
            ..default()
        });
    }
    for population in [0, 3] {
        refused.push(CmaEs {
            population: Some(population),
            ..default()
        });
    }
    // The start and one generation of 6; one more for the mean.
    for (max_evaluations, return_mean) in [(0, false), (6, false), (7, true)] {
        refused.push(CmaEs {
            max_evaluations: Some(max_evaluations),
            return_mean,
            ..default()
        });
    }
    for bounds in [cube(1, -1.0, 1.0), cube(2, 0.5, 1.0)] {
        refused.push(CmaEs {
            bounds,
            ..default()
        });
    }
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
    let edge = CmaEs {
        population: Some(4),
        max_evaluations: Some(5),
        value_tolerance: 0.0,
        step_tolerance: 0.0,
        ..default()
    };
    assert_eq!(run(&edge, sphere, &[1.0, 1.0]).0.evaluations, 5);
}

#[test]
fn a_failing_cost_ends_the_run() {
    // From the ninth call on, in the second generation.
    let failing = |bad: Result<f64, String>| {
        let mut calls = 0;
        let mut cost = |x: &[f64]| {
            calls += 1;
            let value = if calls < 9 {
                Ok(sphere(x))
            } else {
                bad.clone()
            };
            value.map(Evaluation::value_only)
        };
        let result = CmaEs::default().minimize(&mut cost, &[1.0, 1.0]);
        assert_eq!(calls, 9);
        result.expect_err("the run fails")
    };
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(matches!(failing(Ok(bad)), OptimizeError::NonFinite));
    }
    match failing(Err("no shots left".into())) {
        OptimizeError::Cost(e) => assert_eq!(e, "no shots left"),
        other => panic!("{other:?}"),
    }
}
