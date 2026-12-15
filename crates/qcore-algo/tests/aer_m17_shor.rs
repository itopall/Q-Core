//! Cross-checks `order_finding(7, 15, 8)` against Qiskit Aer.
//!
//! Fixture: `fixtures/aer/m17_shor.json`, produced by `tools/gen_aer_fixtures.py`. The
//! probabilities come from Qiskit's `phase_estimation` with a permutation `UnitaryGate`;
//! the QASM text is an independent Gray-code decomposition (`ctrl(k) @ p` is `mcphase`,
//! #91) that Aer also reproduced when the fixture was written.

use qcore_algo::order_finding;
use qcore_ir::Circuit;
use qcore_qasm::parse;
use qcore_sim::StateVector;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m17_shor.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn marginal(circuit: &Circuit, m: usize) -> Vec<f64> {
    let sv = StateVector::from_circuit(circuit).unwrap();
    let mut out = vec![0.0; 1 << m];
    for (i, a) in sv.amplitudes().iter().enumerate() {
        out[i & ((1 << m) - 1)] += a.norm_sqr();
    }
    out
}

fn assert_matches_fixture(label: &str, got: &[f64], case: &Value, m: usize) {
    let expected = case["probabilities"].as_object().expect("probabilities");
    let mut worst = 0.0f64;
    for (key, p) in expected {
        let idx = usize::from_str_radix(key, 2).expect("binary key");
        worst = worst.max((got[idx] - p.as_f64().unwrap()).abs());
    }
    for (idx, &p) in got.iter().enumerate() {
        if !expected.contains_key(&format!("{idx:0m$b}")) {
            worst = worst.max(p);
        }
    }
    assert!(worst < TOLERANCE, "{label}: deviation {worst:e}");
}

#[test]
fn order_finding_matches_aer() {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 1);
    for case in cases {
        let a = case["a"].as_u64().unwrap();
        let n = case["n"].as_u64().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let ours = order_finding(a, n, m).unwrap();
        assert_eq!(
            ours.num_qubits(),
            m + case["num_target"].as_u64().unwrap() as usize
        );
        assert_matches_fixture("order_finding", &marginal(&ours, m), case, m);
    }
}

#[test]
fn qiskit_decomposition_parses_and_matches_aer() {
    let fixture = load();
    for case in fixture["cases"].as_array().expect("cases") {
        let m = case["m"].as_u64().unwrap() as usize;
        let parsed = parse(case["circuit_qasm"].as_str().unwrap()).expect("parse circuit_qasm");
        assert_eq!(
            parsed.num_qubits(),
            m + case["num_target"].as_u64().unwrap() as usize
        );
        assert_matches_fixture("parsed QASM", &marginal(&parsed, m), case, m);
    }
}
