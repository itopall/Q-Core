//! Cross-checks QAOA states, cut expectations and Pauli expectation values against
//! Qiskit (`fixtures/aer/m2_variational.json`, produced by `tools/gen_aer_fixtures.py`).

use num_complex::Complex64;
use qcore_algo::{maxcut_observable, qaoa_maxcut, Edge};
use qcore_ir::{Circuit, Observable};
use qcore_sim::StateVector;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m2_variational.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn amplitudes(case: &Value) -> Vec<Complex64> {
    case["amplitudes"]
        .as_array()
        .expect("amplitudes array")
        .iter()
        .map(|p| Complex64::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Largest |ours − phase·theirs| after removing a global phase taken from the largest amplitude.
fn distance_up_to_global_phase(ours: &[Complex64], theirs: &[Complex64]) -> f64 {
    let (i, _) = theirs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.norm().total_cmp(&b.1.norm()))
        .expect("non-empty state");
    let ratio = ours[i] / theirs[i];
    let phase = ratio / ratio.norm();
    ours.iter()
        .zip(theirs)
        .map(|(a, b)| (a - phase * b).norm())
        .fold(0.0, f64::max)
}

/// Same gate sequence as `mixed5()` in `tools/gen_aer_fixtures.py`.
fn mixed5() -> Circuit {
    let mut c = Circuit::new(5, 0);
    for q in 0..5 {
        c.ry(0.3 + 0.4 * q as f64, q).unwrap();
        c.rx(0.2 + 0.25 * q as f64, q).unwrap();
    }
    for q in 0..4 {
        c.cx(q, q + 1).unwrap();
    }
    c.rz(0.5, 2).unwrap().s(1).unwrap().t(3).unwrap();
    c.cx(4, 0).unwrap().h(2).unwrap().ry(0.9, 4).unwrap();
    c
}

#[test]
fn qaoa_states_and_cut_expectations_match_qiskit() {
    let fixtures = load();
    let cases = fixtures["qaoa"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = case["num_qubits"].as_u64().unwrap() as usize;
        let reps = case["reps"].as_u64().unwrap() as usize;
        let edges: Vec<Edge> = case["edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e[0].as_u64().unwrap() as usize,
                    e[1].as_u64().unwrap() as usize,
                    e[2].as_f64().unwrap(),
                )
            })
            .collect();
        let params = f64s(&case["params"]);

        let circuit = qaoa_maxcut(n, &edges, reps).unwrap().bind(&params).unwrap();
        let sv = StateVector::from_circuit(&circuit).unwrap();
        let distance = distance_up_to_global_phase(sv.amplitudes(), &amplitudes(case));
        assert!(distance < TOLERANCE, "{name}: state deviation {distance:e}");

        let cut = sv
            .expectation(&maxcut_observable(n, &edges).unwrap())
            .unwrap();
        let want = case["cut_expectation"].as_f64().unwrap();
        assert!(
            (cut - want).abs() < TOLERANCE,
            "{name}: cut {cut} vs {want}"
        );
    }
}

#[test]
fn pauli_expectations_match_qiskit() {
    let fixtures = load();
    assert_eq!(fixtures["pauli_state"].as_str(), Some("mixed5"));
    let sv = StateVector::from_circuit(&mixed5()).unwrap();

    let singles = fixtures["pauli"].as_array().unwrap();
    assert_eq!(singles.len(), 10);
    for entry in singles {
        let label = entry["label"].as_str().unwrap();
        let want = entry["expectation"].as_f64().unwrap();
        let got = sv
            .expectation(&Observable::from_labels(&[(label, 1.0)]).unwrap())
            .unwrap();
        assert!((got - want).abs() < TOLERANCE, "{label}: {got} vs {want}");
    }

    let sum = &fixtures["weighted_sum"];
    let terms: Vec<(String, f64)> = sum["terms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t[0].as_str().unwrap().to_owned(), t[1].as_f64().unwrap()))
        .collect();
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    let got = sv
        .expectation(&Observable::from_labels(&refs).unwrap())
        .unwrap();
    let want = sum["expectation"].as_f64().unwrap();
    assert!(
        (got - want).abs() < TOLERANCE,
        "weighted sum: {got} vs {want}"
    );
}
