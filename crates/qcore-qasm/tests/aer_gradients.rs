//! Exact and shot-based gradients (M13) against Qiskit Aer:
//! `fixtures/aer/m13_variational.json` (`gradients` key), produced by
//! `tools/gen_aer_fixtures.py` (#181).
//!
//! Each case is a parametric OpenQASM 3 circuit (`input float[64]` parameters in
//! `param_names` order) covering single-qubit rotations, shared and scaled parameters,
//! `p` and `cp` gates, and entangled 3- and 4-qubit circuits with multi-term Pauli
//! observables. The fixture stores exact `⟨O⟩` and exact gradients computed from Aer's
//! `statevector` method:
//!
//! - [`qcore_rt::gradient`] (adjoint differentiation) matches `value` and every
//!   `gradient[i]` within `1e-10`;
//! - [`qcore_rt::parameter_shift`] on [`StateVectorBackend`] (`20_000` shots, fixed
//!   seed, default [`EstimateOptions`]) matches every fixture gradient component within
//!   `5 * std_errors[i]`, with `std_errors[i] > 0` for every used parameter.

use qcore_ir::Observable;
use qcore_qasm::parse;
use qcore_rt::{gradient, parameter_shift, EstimateOptions};
use qcore_sim::StateVectorBackend;
use serde_json::Value;

const EXACT_TOL: f64 = 1e-10;
const SHOTS: usize = 20_000;
const SEED: u64 = 2026;

fn load_cases() -> Vec<Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m13_variational.json"
    );
    let root: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    root["gradients"]
        .as_array()
        .expect("gradients array")
        .clone()
}

fn parse_observable(case: &Value) -> Observable {
    let owned: Vec<(String, f64)> = case["terms"]
        .as_array()
        .expect("terms")
        .iter()
        .map(|t| {
            (
                t[0].as_str().expect("pauli label").to_owned(),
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
        .expect("f64 array")
        .iter()
        .map(|v| v.as_f64().expect("f64"))
        .collect()
}

#[test]
fn adjoint_gradient_matches_aer_fixtures() {
    let cases = load_cases();
    assert_eq!(cases.len(), 5, "expected 5 gradient fixture cases");

    for case in &cases {
        let name = case["name"].as_str().expect("name");
        let num_qubits = case["num_qubits"].as_u64().expect("num_qubits") as usize;
        let qasm = case["qasm"].as_str().expect("qasm");
        let param_names = case["param_names"].as_array().expect("param_names");
        let values = f64_vec(&case["values"]);
        let expected_value = case["value"].as_f64().expect("value");
        let expected_grad = f64_vec(&case["gradient"]);

        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
        assert_eq!(circuit.num_qubits(), num_qubits, "{name}: qubit count");
        assert_eq!(
            circuit.num_params(),
            param_names.len(),
            "{name}: param count"
        );
        assert_eq!(values.len(), param_names.len(), "{name}: values length");
        assert_eq!(
            expected_grad.len(),
            param_names.len(),
            "{name}: fixture gradient length"
        );

        let obs = parse_observable(case);
        let got = gradient(&circuit, &obs, &values)
            .unwrap_or_else(|e| panic!("{name}: gradient failed: {e}"));

        let val_diff = (got.value - expected_value).abs();
        assert!(
            val_diff < EXACT_TOL,
            "{name}: value mismatch: got {}, expected {}, diff {val_diff:e}",
            got.value,
            expected_value
        );

        assert_eq!(got.gradient.len(), expected_grad.len(), "{name}: grad len");
        for (i, (&g, &e)) in got.gradient.iter().zip(&expected_grad).enumerate() {
            let diff = (g - e).abs();
            assert!(
                diff < EXACT_TOL,
                "{name}: gradient[{i}] mismatch: got {g}, expected {e}, diff {diff:e}"
            );
        }
    }
}

#[test]
fn parameter_shift_matches_aer_fixtures() {
    let cases = load_cases();
    assert_eq!(cases.len(), 5, "expected 5 gradient fixture cases");

    let backend = StateVectorBackend::default();
    let options = EstimateOptions::default();

    for (idx, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().expect("name");
        let qasm = case["qasm"].as_str().expect("qasm");
        let values = f64_vec(&case["values"]);
        let expected_grad = f64_vec(&case["gradient"]);

        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
        let obs = parse_observable(case);

        let shift = parameter_shift(
            &backend,
            &circuit,
            &obs,
            &values,
            SHOTS,
            SEED + idx as u64,
            options,
        )
        .unwrap_or_else(|e| panic!("{name}: parameter_shift failed: {e}"));

        assert_eq!(
            shift.gradient.len(),
            expected_grad.len(),
            "{name}: grad len"
        );
        assert_eq!(
            shift.std_errors.len(),
            expected_grad.len(),
            "{name}: std_errors len"
        );

        for (i, ((&g, &se), &expected)) in shift
            .gradient
            .iter()
            .zip(&shift.std_errors)
            .zip(&expected_grad)
            .enumerate()
        {
            assert!(
                se > 0.0 && se.is_finite(),
                "{name}: std_errors[{i}] = {se} must be finite and positive"
            );
            let diff = (g - expected).abs();
            let bound = 5.0 * se;
            assert!(
                diff <= bound,
                "{name}: gradient[{i}] = {g}, expected {expected}, diff {diff:e} > 5σ ({bound:e})"
            );
        }
    }
}
