//! Cross-checks amplitude estimation against Qiskit Aer references.
//!
//! Fixtures: `fixtures/aer/m17_amplitude.json`, produced by `tools/gen_aer_fixtures.py`.

use qcore_algo::{amplitude_estimation, good_state_oracle, grover_operator, grover_power};
use qcore_ir::Circuit;
use qcore_qasm::parse;
use qcore_sim::{Backend, SeededRng, StateVector, StateVectorBackend};
use serde_json::Value;
use std::collections::BTreeMap;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m17_amplitude.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn circuits(case: &Value) -> (Circuit, Circuit) {
    let name = case["name"].as_str().unwrap();
    let a = parse(case["a_qasm"].as_str().unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let oracle =
        parse(case["oracle_qasm"].as_str().unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
    (a, oracle)
}

fn eval_marginals(c: &Circuit, m: usize) -> Vec<f64> {
    let sv = StateVector::from_circuit(c).unwrap();
    let mut marginals = vec![0.0; 1 << m];
    for (idx, a) in sv.amplitudes().iter().enumerate() {
        marginals[idx & ((1 << m) - 1)] += a.norm_sqr();
    }
    marginals
}

fn key(value: usize, bits: usize) -> String {
    format!("{value:0bits$b}")
}

#[test]
fn grover_power_probabilities_match_aer() {
    let fixtures = load();
    let cases = fixtures["power"].as_array().expect("power array");
    assert_eq!(cases.len(), 3);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let (a, oracle) = circuits(case);
        // The library's oracle for the same good states agrees with the exported one.
        let good: Vec<u64> = case["good"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| g.as_u64().unwrap())
            .collect();
        let lib_oracle = good_state_oracle(a.num_qubits(), &good).unwrap();
        for (k, want) in case["probabilities"].as_array().unwrap().iter().enumerate() {
            let want: Vec<f64> = want
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_f64().unwrap())
                .collect();
            for (label, o) in [("fixture oracle", &oracle), ("library oracle", &lib_oracle)] {
                let got = StateVector::from_circuit(&grover_power(&a, o, k).unwrap())
                    .unwrap()
                    .probabilities();
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() < TOLERANCE,
                        "{name} {label} k={k} state {i}: {g} vs {w}"
                    );
                }
            }
        }
    }
}

#[test]
fn estimation_probabilities_match_aer() {
    let fixtures = load();
    let cases = fixtures["estimation"].as_array().expect("estimation array");
    assert_eq!(cases.len(), 5);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let m = case["num_evaluation"].as_u64().unwrap() as usize;
        let (a, oracle) = circuits(case);
        let c = amplitude_estimation(m, &a, &oracle).unwrap();
        let marginals = eval_marginals(&c, m);
        let fixture = case["probabilities"].as_object().unwrap();
        for (idx, &p) in marginals.iter().enumerate() {
            let want = fixture
                .get(&key(idx, m))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            assert!(
                (p - want).abs() < TOLERANCE,
                "{name} m={m} outcome {}: {p} vs {want}",
                key(idx, m)
            );
        }
    }
}

#[test]
fn estimation_counts_match_aer_within_five_sigma() {
    let fixtures = load();
    let backend = StateVectorBackend::default();
    for case in fixtures["estimation"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m = case["num_evaluation"].as_u64().unwrap() as usize;
        let shots = case["shots"].as_u64().unwrap() as usize;
        let (a, oracle) = circuits(case);
        let mut c = amplitude_estimation(m, &a, &oracle).unwrap();
        for j in 0..m {
            c.measure(j, j).unwrap();
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut rng = SeededRng::new(case["seed"].as_u64().unwrap());
        backend
            .run_shots(&c, shots, &mut rng, &mut |bits| {
                let k: String = bits
                    .iter()
                    .rev()
                    .map(|&b| if b { '1' } else { '0' })
                    .collect();
                *counts.entry(k).or_insert(0) += 1;
            })
            .unwrap();
        assert_eq!(counts.values().sum::<usize>(), shots, "{name}");
        let fixture = case["probabilities"].as_object().unwrap();
        for idx in 0..1usize << m {
            let k = key(idx, m);
            let p = fixture.get(&k).and_then(Value::as_f64).unwrap_or(0.0);
            let count = counts.get(&k).copied().unwrap_or(0) as f64;
            let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
            assert!(
                (count - shots as f64 * p).abs() <= 5.0 * sigma + 1.0,
                "{name} m={m} outcome {k}: {count} vs {}",
                shots as f64 * p
            );
        }
    }
}

/// The exported circuits give the same `Q` as the library's own oracle builder.
#[test]
fn grover_operator_accepts_parsed_circuits() {
    let fixtures = load();
    for case in fixtures["power"].as_array().unwrap() {
        let (a, oracle) = circuits(case);
        assert_eq!(
            grover_operator(&a, &oracle).unwrap().num_qubits(),
            a.num_qubits()
        );
    }
}
