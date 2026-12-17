//! Hessians, metric tensors and natural gradients (M23) against Qiskit Aer:
//! `fixtures/aer/m23_variational_extensions.json` (`hessians` and `metric` keys),
//! produced by `tools/gen_aer_fixtures.py` (#324, `docs/variational-extensions.md` D7).
//!
//! Each case is a parametric OpenQASM 3 circuit (`input float[64]` parameters in
//! `param_names` order). The fixture's Hessian comes from the second-order
//! parameter-shift rule on Aer's exact expectation values, its metric from derivative
//! states built with Qiskit's `Statevector`, and its natural gradient from
//! `solve(g + εI, gradient)`:
//!
//! - [`qcore_rt::hessian`] matches `value`, `gradient` and `hessian` within `1e-10`;
//! - [`qcore_rt::parameter_shift_hessian`] (`20_000` shots) matches every entry within
//!   `5σ`;
//! - [`qcore_rt::metric_tensor`] and [`qcore_rt::natural_gradient`] match `metric` and
//!   `natural_gradient` within `1e-10`.

use qcore_ir::{Circuit, Observable};
use qcore_qasm::parse;
use qcore_rt::{
    hessian, metric_tensor, natural_gradient, parameter_shift_hessian, EstimateOptions,
};
use qcore_sim::StateVectorBackend;
use serde_json::Value;

const EXACT_TOL: f64 = 1e-10;
const SHOTS: usize = 20_000;
const SEED: u64 = 2323;
const NUM_CASES: usize = 6;

fn load(key: &str) -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m23_variational_extensions.json"
    );
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    let cases = root[key].as_array().expect("cases array").clone();
    assert_eq!(cases.len(), NUM_CASES, "{key}: case count");
    cases
}

fn observable(case: &Value) -> Observable {
    let owned: Vec<(String, f64)> = case["terms"]
        .as_array()
        .expect("terms")
        .iter()
        .map(|t| {
            (
                t[0].as_str().expect("label").to_owned(),
                t[1].as_f64().expect("coeff"),
            )
        })
        .collect();
    let refs: Vec<(&str, f64)> = owned.iter().map(|(s, c)| (s.as_str(), *c)).collect();
    Observable::from_labels(&refs).expect("valid observable")
}

fn f64_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|v| v.as_f64().expect("f64"))
        .collect()
}

/// A row-major matrix from the fixture's list of rows.
fn matrix(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .flat_map(f64_vec)
        .collect()
}

fn circuit(case: &Value) -> (String, Circuit, Vec<f64>) {
    let name = case["name"].as_str().expect("name").to_owned();
    let c = parse(case["qasm"].as_str().expect("qasm"))
        .unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
    let values = f64_vec(&case["values"]);
    assert_eq!(c.num_params(), values.len(), "{name}: parameter count");
    (name, c, values)
}

fn assert_close(name: &str, what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: {what} length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() < tol,
            "{name}: {what}[{i}] = {g}, expected {w}"
        );
    }
}

#[test]
fn exact_hessians_match_aer() {
    for case in &load("hessians") {
        let (name, c, values) = circuit(case);
        let h = hessian(&c, &observable(case), &values)
            .unwrap_or_else(|e| panic!("{name}: hessian failed: {e}"));
        let value = case["value"].as_f64().expect("value");
        assert!(
            (h.value - value).abs() < EXACT_TOL,
            "{name}: value {} vs {value}",
            h.value
        );
        assert_close(
            &name,
            "gradient",
            &h.gradient,
            &f64_vec(&case["gradient"]),
            EXACT_TOL,
        );
        assert_close(
            &name,
            "hessian",
            &h.hessian,
            &matrix(&case["hessian"]),
            EXACT_TOL,
        );
    }
}

#[test]
fn shot_hessians_match_aer_within_five_sigma() {
    let backend = StateVectorBackend::default();
    for (i, case) in load("hessians").iter().enumerate() {
        let (name, c, values) = circuit(case);
        let est = parameter_shift_hessian(
            &backend,
            &c,
            &observable(case),
            &values,
            SHOTS,
            SEED + i as u64,
            EstimateOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{name}: parameter_shift_hessian failed: {e}"));
        let want = matrix(&case["hessian"]);
        for (k, ((&h, &se), &w)) in est
            .hessian
            .iter()
            .zip(&est.std_errors)
            .zip(&want)
            .enumerate()
        {
            assert!(se > 0.0 && se.is_finite(), "{name}: std_errors[{k}] = {se}");
            assert!(
                (h - w).abs() <= 5.0 * se,
                "{name}: entry {k} = {h}, expected {w} (σ = {se})"
            );
        }
    }
}

#[test]
fn metric_tensors_and_natural_gradients_match_aer() {
    for case in &load("metric") {
        let (name, c, values) = circuit(case);
        let g = metric_tensor(&c, &values).unwrap_or_else(|e| panic!("{name}: metric failed: {e}"));
        assert_close(&name, "metric", &g, &matrix(&case["metric"]), EXACT_TOL);
        let eps = case["regularization"].as_f64().expect("regularization");
        let r = natural_gradient(&c, &observable(case), &values, eps)
            .unwrap_or_else(|e| panic!("{name}: natural_gradient failed: {e}"));
        assert_close(
            &name,
            "natural_gradient",
            &r.direction,
            &f64_vec(&case["natural_gradient"]),
            EXACT_TOL,
        );
    }
}
