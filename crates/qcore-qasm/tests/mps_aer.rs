//! The MPS backend against Aer's `matrix_product_state` method on low-entanglement
//! circuits of 24–48 qubits (`fixtures/aer/m7_mps.json`, produced by
//! `tools/gen_aer_fixtures.py`): Pauli expectation values.

use qcore_qasm::parse;
use qcore_sim::{MpsState, SeededRng};
use serde_json::Value;

#[test]
fn pauli_expectations_match_aer_matrix_product_state() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m7_mps.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixtures: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 4, "fixture cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap()
        );
        let mut state = MpsState::zero(circuit.num_qubits());
        state.run_circuit(&circuit, &mut SeededRng::new(0)).unwrap();
        assert!(
            state.report().discarded_weight < 1e-13,
            "{name}: {:?}",
            state.report()
        );
        for entry in case["paulis"].as_array().unwrap() {
            let label = entry[0].as_str().unwrap();
            let want = entry[1].as_f64().unwrap();
            let got = state.expectation_label(label).unwrap();
            assert!(
                (got - want).abs() < 1e-10,
                "{name}: ⟨{label}⟩ {got} vs {want}"
            );
        }
    }
}
