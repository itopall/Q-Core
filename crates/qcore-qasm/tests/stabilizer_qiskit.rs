//! The stabilizer backend against Qiskit's own `StabilizerState` on `random_clifford`
//! circuits of up to 60 qubits (`fixtures/aer/m6_stabilizer.json`, produced by
//! `tools/gen_aer_fixtures.py`): exact Pauli expectation values.

use qcore_qasm::parse;
use qcore_sim::{SeededRng, StabilizerState};
use serde_json::Value;

#[test]
fn pauli_expectations_match_qiskit_stabilizer_state() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m6_stabilizer.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let fixtures: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 3, "fixture cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap()
        );
        let mut state = StabilizerState::zero(circuit.num_qubits());
        state.run_circuit(&circuit, &mut SeededRng::new(0)).unwrap();
        for entry in case["paulis"].as_array().unwrap() {
            let label = entry[0].as_str().unwrap();
            let want = entry[1].as_i64().unwrap();
            let got = state.expectation(label).unwrap();
            assert_eq!(i64::from(got), want, "{name}: ⟨{label}⟩");
        }
    }
}
