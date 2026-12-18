//! MINPACK-2's `dcsrch` line search (M25, `docs/newton-cg-lbfgsb.md` D3 and D6): every
//! trial step, the accepted step and the final task against SciPy 1.15.3's `DCSRCH`
//! (`fixtures/scipy/dcsrch.json` from `tools/gen_scipy_fixtures.py`).

use qcore_rt::optimize::{dcsrch, Dcsrch, DcsrchOptions, DcsrchTask};
use serde_json::Value;
use std::convert::Infallible;

/// Owner decision 3: `1e-12` relative for `dcsrch`.
const TOLERANCE: f64 = 1e-12;

/// SciPy's `scalar_search_wolfe1` passes `maxiter = 100`.
const MAX_ITERATIONS: usize = 100;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/scipy/dcsrch.json"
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

fn rosenbrock2(x: &[f64]) -> (f64, Vec<f64>) {
    let a = x[1] - x[0] * x[0];
    let b = 1.0 - x[0];
    let value = 100.0 * (a * a) + b * b;
    (value, vec![-400.0 * x[0] * a - 2.0 * b, 200.0 * a])
}

/// φ(α) and φ'(α) of a fixture case, in the generator's order of operations
/// (`dcsrch_phi`).
fn phi_of(spec: &Value) -> Box<dyn Fn(f64) -> (f64, f64)> {
    match spec["kind"].as_str().expect("kind") {
        "quadratic" => {
            let a = num(&spec["min"]);
            Box::new(move |alpha| {
                let d = alpha - a;
                (d * d, 2.0 * d)
            })
        }
        "linear" => Box::new(|alpha| (-alpha, -1.0)),
        "rosenbrock2_ray" => {
            let x = floats(&spec["x"]);
            let d = floats(&spec["d"]);
            Box::new(move |alpha| {
                let p = [x[0] + alpha * d[0], x[1] + alpha * d[1]];
                let (value, gradient) = rosenbrock2(&p);
                let mut slope = 0.0;
                for (g, di) in gradient.iter().zip(&d) {
                    slope += g * di;
                }
                (value, slope)
            })
        }
        other => panic!("unknown fixture function {other}"),
    }
}

fn options(case: &Value) -> DcsrchOptions {
    DcsrchOptions {
        ftol: num(&case["ftol"]),
        gtol: num(&case["gtol"]),
        xtol: num(&case["xtol"]),
        stpmin: num(&case["stpmin"]),
        stpmax: num(&case["stpmax"]),
    }
}

#[test]
fn dcsrch_matches_scipy_trial_for_trial() {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let f = phi_of(&case["phi"]);
        let phi0 = num(&case["phi0"]);
        let derphi0 = num(&case["derphi0"]);
        let (f0, g0) = f(0.0);
        assert!(close(f0, phi0) && close(g0, derphi0), "{name}: φ(0)");

        let mut trials = Vec::new();
        let mut phi = |alpha: f64| -> Result<(f64, f64), Infallible> {
            let (value, slope) = f(alpha);
            trials.push((alpha, value, slope));
            Ok((value, slope))
        };
        let result = dcsrch(
            &mut phi,
            num(&case["alpha1"]),
            phi0,
            derphi0,
            &options(case),
            MAX_ITERATIONS,
        )
        .unwrap();

        // SciPy records φ then φ' at each trial step.
        let calls = case["calls"].as_array().expect("calls");
        assert_eq!(calls.len(), 2 * trials.len(), "{name}: number of trials");
        for (k, (pair, &(alpha, value, slope))) in calls.chunks(2).zip(&trials).enumerate() {
            assert_eq!(pair[0]["kind"], "phi", "{name}: call {k}");
            assert_eq!(pair[1]["kind"], "derphi", "{name}: call {k}");
            let want_alpha = num(&pair[0]["alpha"]);
            assert_eq!(num(&pair[1]["alpha"]), want_alpha, "{name}: call {k}");
            assert!(
                close(alpha, want_alpha),
                "{name}: trial {k}: α {alpha} vs {want_alpha}"
            );
            assert!(
                close(value, num(&pair[0]["value"])),
                "{name}: trial {k}: φ {value}"
            );
            assert!(
                close(slope, num(&pair[1]["slope"])),
                "{name}: trial {k}: φ' {slope}"
            );
        }

        assert_eq!(
            result.task.message(),
            case["task"].as_str().expect("task"),
            "{name}"
        );
        match case["stp"].as_f64() {
            Some(want) => {
                let got = result.step.unwrap_or_else(|| panic!("{name}: no step"));
                assert!(close(got, want), "{name}: step {got} vs {want}");
                // The accepted step is the last one evaluated.
                assert_eq!(Some(&got), trials.last().map(|t| &t.0), "{name}");
            }
            None => assert_eq!(result.step, None, "{name}"),
        }
        assert!(close(result.value, num(&case["phi_stp"])), "{name}: φ(stp)");
    }
}

#[test]
fn the_reverse_communication_form_takes_the_same_steps() {
    // Drive `Dcsrch::iterate` by hand on the extrapolating quadratic, as L-BFGS-B's
    // `lnsrlb` does, and compare with the driver.
    let fixture = load();
    let case = fixture["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == "quadratic_extrapolate")
        .expect("case");
    let f = phi_of(&case["phi"]);
    let mut search = Dcsrch::new(options(case));
    let (mut stp, mut task) = search.iterate(
        num(&case["alpha1"]),
        num(&case["phi0"]),
        num(&case["derphi0"]),
    );
    let mut steps = Vec::new();
    while task == DcsrchTask::Evaluate {
        steps.push(stp);
        let (value, slope) = f(stp);
        (stp, task) = search.iterate(stp, value, slope);
    }
    assert_eq!(task, DcsrchTask::Convergence);
    let want: Vec<f64> = case["calls"]
        .as_array()
        .expect("calls")
        .iter()
        .filter(|c| c["kind"] == "phi")
        .map(|c| num(&c["alpha"]))
        .collect();
    assert_eq!(steps.len(), want.len());
    for (got, want) in steps.iter().zip(&want) {
        assert!(close(*got, *want), "{got} vs {want}");
    }
}

#[test]
fn identical_across_runs() {
    let fixture = load();
    for case in fixture["cases"].as_array().expect("cases") {
        let run = || {
            let f = phi_of(&case["phi"]);
            let mut phi = |a: f64| -> Result<(f64, f64), Infallible> { Ok(f(a)) };
            dcsrch(
                &mut phi,
                num(&case["alpha1"]),
                num(&case["phi0"]),
                num(&case["derphi0"]),
                &options(case),
                MAX_ITERATIONS,
            )
            .unwrap()
        };
        let (a, b) = (run(), run());
        assert_eq!(a.step.map(f64::to_bits), b.step.map(f64::to_bits));
        assert_eq!(a.value.to_bits(), b.value.to_bits());
        assert_eq!(a.task, b.task);
    }
}
