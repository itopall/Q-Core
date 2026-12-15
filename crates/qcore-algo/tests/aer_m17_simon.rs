//! Cross-checks the Simon circuits against Qiskit Aer.
//!
//! Fixture: `fixtures/aer/m17_simon.json`, produced by `tools/gen_aer_fixtures.py`.

use qcore_algo::simon;
use qcore_sim::StateVector;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

#[test]
fn simon_input_register_matches_aer() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m17_simon.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixture: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    let cases = fixture["cases"].as_array().expect("cases array");
    assert!(cases.len() >= 10);
    let mut max_n = 0;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["n"].as_u64().unwrap() as usize;
        let secret = case["secret"].as_u64().unwrap();
        max_n = max_n.max(n);
        let want: Vec<f64> = case["probabilities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_f64().unwrap())
            .collect();
        assert_eq!(want.len(), 1 << n, "{name}");
        let probs = StateVector::from_circuit(&simon(n, secret).unwrap())
            .unwrap()
            .probabilities();
        let mut got = vec![0.0; 1 << n];
        for (i, p) in probs.iter().enumerate() {
            got[i & ((1 << n) - 1)] += p;
        }
        for (y, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < TOLERANCE, "{name} y={y}: {g} vs {w}");
        }
    }
    assert_eq!(max_n, 5);
}
