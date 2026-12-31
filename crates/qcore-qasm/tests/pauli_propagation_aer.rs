//! Pauli propagation against Aer's `matrix_product_state` method on circuits of 24–48
//! qubits (`fixtures/aer/m7_mps.json`, also read by `mps_aer.rs`).

use qcore_qasm::parse;
use qcore_sim::pauli_prop::propagate;
use qcore_sim::PauliPropagationOptions;
use serde_json::Value;

#[test]
fn expectations_match_aer_within_the_reported_bound() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m7_mps.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixtures: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    let mut exact = 0;
    for case in fixtures["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        for entry in case["paulis"].as_array().unwrap() {
            let label = entry[0].as_str().unwrap();
            let want = entry[1].as_f64().unwrap();
            let options = PauliPropagationOptions::default();
            let p = propagate(&circuit, &[(label, 1.0)], options).unwrap();
            let error = (p.value - want).abs();
            // Aer's own truncation leaves up to about 5e-11.
            assert!(
                error < p.error_bound + 1e-10,
                "{name}: ⟨{label}⟩ {p:?} vs {want}"
            );
            assert!(error < 1e-4, "{name}: ⟨{label}⟩ {p:?} vs {want}");
            exact += usize::from(p.dropped_terms == 0);
        }
    }
    assert!(exact >= 10, "{exact} values came without a cut");
}
