//! Cross-checks Q-Core Suzuki product formulas and iterative phase estimation against
//! Qiskit Aer references (`docs/variational-extensions.md`, D7).
//!
//! Fixtures: the `suzuki` and `ipe` sections of
//! `fixtures/aer/m23_variational_extensions.json`, produced by `tools/gen_aer_fixtures.py`.

use num_complex::Complex64;
use qcore_algo::{iterative_phase_estimation_from, trotter, TrotterOrder};
use qcore_ir::{Angle, Circuit, Observable};
use qcore_qasm::parse;
use qcore_sim::{
    Backend, DensityMatrix, MpsBackend, SeededRng, SimOptions, StateVector, StateVectorBackend,
};
use serde_json::Value;
use std::collections::BTreeMap;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m23_variational_extensions.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn parse_amplitudes(case: &Value) -> Vec<Complex64> {
    case["amplitudes"]
        .as_array()
        .expect("amplitudes array")
        .iter()
        .map(|pair| {
            Complex64::new(
                pair[0].as_f64().expect("real part"),
                pair[1].as_f64().expect("imaginary part"),
            )
        })
        .collect()
}

fn parse_observable(case: &Value) -> Observable {
    let terms: Vec<(&str, f64)> = case["terms"]
        .as_array()
        .expect("terms array")
        .iter()
        .map(|entry| {
            (
                entry[0].as_str().expect("pauli label"),
                entry[1].as_f64().expect("pauli coeff"),
            )
        })
        .collect();
    Observable::from_labels(&terms).expect("valid observable terms")
}

/// Count key of a register, highest clbit first.
fn bits_to_key(bits: &[bool]) -> String {
    bits.iter()
        .rev()
        .map(|&b| if b { '1' } else { '0' })
        .collect()
}

#[test]
fn suzuki_matches_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["suzuki"].as_array().expect("suzuki array");
    assert_eq!(cases.len(), 5, "expected 5 Suzuki fixture cases");

    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let num_qubits = case["num_qubits"].as_u64().unwrap() as usize;
        let obs = parse_observable(case);
        assert_eq!(obs.num_qubits(), num_qubits, "{name}: observable width");
        let time = case["time"].as_f64().unwrap();
        let time_is_param = case["time_is_param"].as_bool().unwrap();
        let steps = case["steps"].as_u64().unwrap() as usize;
        let order = TrotterOrder::Suzuki(case["order"].as_u64().unwrap() as usize);
        let identity_coeff = case["identity_coeff"].as_f64().unwrap();
        let prep = parse(case["prep_qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse prep_qasm: {e}"));
        assert_eq!(prep.num_qubits(), num_qubits, "{name}: prep qubit count");
        let theirs = parse_amplitudes(case);

        let evolution = if time_is_param {
            trotter(&obs, Angle::param(0), steps, order).unwrap()
        } else {
            trotter(&obs, time, steps, order).unwrap()
        };
        let mut full = Circuit::new(num_qubits, 0);
        for op in prep.ops().iter().chain(evolution.ops()) {
            full.push(op.clone()).unwrap();
        }
        let bound = if time_is_param {
            full.bind(&[time]).unwrap()
        } else {
            full
        };

        let sv = StateVector::from_circuit(&bound).unwrap();
        let identity_phase = Complex64::from_polar(1.0, -identity_coeff * time);
        assert_eq!(
            sv.amplitudes().len(),
            theirs.len(),
            "{name}: state dimension"
        );
        let max_diff = sv
            .amplitudes()
            .iter()
            .zip(&theirs)
            .map(|(&a, b)| (a * identity_phase - b).norm())
            .fold(0.0, f64::max);
        if max_diff >= TOLERANCE {
            failures.push(format!("{name}: max amplitude deviation {max_diff:e}"));
        }
    }
    assert!(
        failures.is_empty(),
        "Suzuki mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}

/// The IPE circuit of a fixture case: `powers[j]` repeats `unitary_qasm` `2^j` times.
fn ipe_circuit(case: &Value) -> Circuit {
    let name = case["name"].as_str().unwrap();
    let m = case["num_bits"].as_u64().unwrap() as usize;
    let num_target = case["num_target"].as_u64().unwrap() as usize;
    let unitary = parse(case["unitary_qasm"].as_str().unwrap())
        .unwrap_or_else(|e| panic!("{name}: parse unitary_qasm: {e}"));
    let prep = parse(case["prep_qasm"].as_str().unwrap())
        .unwrap_or_else(|e| panic!("{name}: parse prep_qasm: {e}"));
    assert_eq!(unitary.num_qubits(), num_target, "{name}: unitary width");
    assert_eq!(prep.num_qubits(), num_target, "{name}: prep width");
    let powers: Vec<Circuit> = (0..m)
        .map(|j| {
            let mut p = Circuit::new(num_target, 0);
            for _ in 0..(1usize << j) {
                for op in unitary.ops() {
                    p.push(op.clone()).unwrap();
                }
            }
            p
        })
        .collect();
    iterative_phase_estimation_from(m, &prep, &powers).unwrap()
}

fn fixture_probability(case: &Value, key: &str) -> f64 {
    case["probabilities"]
        .get(key)
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

#[test]
fn ipe_outcome_average_matches_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["ipe"].as_array().expect("ipe array");
    assert_eq!(cases.len(), 5, "expected 5 IPE fixture cases");

    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let m = case["num_bits"].as_u64().unwrap() as usize;
        let c = ipe_circuit(case);
        let avg = DensityMatrix::outcome_average(&c, None, SimOptions::default()).unwrap();
        let ours: BTreeMap<String, f64> = avg
            .registers
            .iter()
            .map(|(bits, p)| (bits_to_key(bits), *p))
            .collect();
        for k in 0..(1usize << m) {
            let key = format!("{k:0m$b}");
            let mine = ours.get(&key).copied().unwrap_or(0.0);
            let theirs = fixture_probability(case, &key);
            let diff = (mine - theirs).abs();
            if diff >= TOLERANCE {
                failures.push(format!(
                    "{name}: key {key} probability {mine} vs fixture {theirs} (diff {diff:e})"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "IPE probability mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}

#[test]
fn ipe_shots_match_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["ipe"].as_array().expect("ipe array");
    assert_eq!(cases.len(), 5, "expected 5 IPE fixture cases");

    let backends: [(&str, Box<dyn Backend>); 2] = [
        ("state vector", Box::new(StateVectorBackend::default())),
        ("MPS", Box::new(MpsBackend::default())),
    ];
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let m = case["num_bits"].as_u64().unwrap() as usize;
        let shots = case["shots"].as_u64().unwrap() as usize;
        let seed = case["seed"].as_u64().unwrap();
        let c = ipe_circuit(case);

        for (backend_name, backend) in &backends {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut rng = SeededRng::new(seed);
            backend
                .run_shots(&c, shots, &mut rng, &mut |bits| {
                    *counts.entry(bits_to_key(bits)).or_insert(0) += 1;
                })
                .unwrap();
            assert_eq!(counts.values().sum::<usize>(), shots, "{name}: shots");

            for k in 0..(1usize << m) {
                let key = format!("{k:0m$b}");
                let p = fixture_probability(case, &key);
                let count = counts.get(&key).copied().unwrap_or(0);
                if p < 1e-6 {
                    if count > 3 {
                        failures.push(format!(
                            "{name} ({backend_name}): key {key} has p={p:e} but count={count}"
                        ));
                    }
                    continue;
                }
                let expected = shots as f64 * p;
                let bound = 5.0 * (shots as f64 * p * (1.0 - p)).sqrt() + 1.0;
                let diff = (count as f64 - expected).abs();
                if diff > bound {
                    failures.push(format!(
                        "{name} ({backend_name}): key {key} count={count}, expected={expected:.2}, diff={diff:.2} > 5σ+1 ({bound:.2})"
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "IPE shot mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}
