//! Cross-checks Q-Core state vectors against Qiskit Aer references.
//!
//! Fixtures: `fixtures/aer/m1_statevectors.json`, produced by `tools/gen_aer_fixtures.py`.

use num_complex::Complex64;
use qcore_algo::{append_qft, bell, bernstein_vazirani, deutsch_jozsa, ghz, grover, DjOracle};
use qcore_ir::Circuit;
use qcore_sim::StateVector;
use serde_json::Value;
use std::collections::BTreeSet;

const TOLERANCE: f64 = 1e-10;

/// Every case the fixture file must contain, built the Q-Core way.
const CASES: &[&str] = &[
    "bell",
    "ghz_5",
    "dj_constant0_n4",
    "dj_constant1_n4",
    "dj_balanced_n4_m11",
    "bv_n5_s22",
    "qft_n4_x5",
    "qft_n5_mixed",
    "grover_n3_m5_k2",
    "grover_n4_m3_12_k2",
    "grover_n5_m1_7_30_k1",
];

fn qft_after(n: usize, prepare: impl FnOnce(&mut Circuit)) -> Circuit {
    let mut c = Circuit::new(n, 0);
    prepare(&mut c);
    append_qft(&mut c, &(0..n).collect::<Vec<_>>()).unwrap();
    c
}

fn build(name: &str) -> Circuit {
    match name {
        "bell" => bell(),
        "ghz_5" => ghz(5).unwrap(),
        "dj_constant0_n4" => deutsch_jozsa(4, DjOracle::Constant(false)).unwrap(),
        "dj_constant1_n4" => deutsch_jozsa(4, DjOracle::Constant(true)).unwrap(),
        "dj_balanced_n4_m11" => deutsch_jozsa(4, DjOracle::Balanced(0b1011)).unwrap(),
        "bv_n5_s22" => bernstein_vazirani(5, 0b10110).unwrap(),
        "qft_n4_x5" => qft_after(4, |c| {
            c.x(0).unwrap().x(2).unwrap();
        }),
        "qft_n5_mixed" => qft_after(5, |c| {
            c.h(0)
                .unwrap()
                .ry(0.7, 2)
                .unwrap()
                .x(4)
                .unwrap()
                .cx(4, 1)
                .unwrap();
        }),
        "grover_n3_m5_k2" => grover(3, &[5], Some(2)).unwrap(),
        "grover_n4_m3_12_k2" => grover(4, &[3, 12], Some(2)).unwrap(),
        "grover_n5_m1_7_30_k1" => grover(5, &[1, 7, 30], Some(1)).unwrap(),
        other => panic!("fixture case {other:?} has no Q-Core builder"),
    }
}

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m1_statevectors.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn amplitudes(case: &Value) -> Vec<Complex64> {
    case["amplitudes"]
        .as_array()
        .expect("amplitudes array")
        .iter()
        .map(|pair| {
            let re = pair[0].as_f64().expect("real part");
            let im = pair[1].as_f64().expect("imaginary part");
            Complex64::new(re, im)
        })
        .collect()
}

/// Largest |ours - phase * theirs| after removing a global phase taken from the largest amplitude.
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

fn distance_exact(ours: &[Complex64], theirs: &[Complex64]) -> f64 {
    ours.iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

#[test]
fn fixture_file_covers_exactly_the_expected_cases() {
    let fixtures = load();
    let names: BTreeSet<&str> = fixtures["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, CASES.iter().copied().collect::<BTreeSet<_>>());
}

#[test]
fn qcore_matches_aer_on_every_fixture() {
    let fixtures = load();
    let mut failures = Vec::new();
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let theirs = amplitudes(case);
        let circuit = build(name);
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}: qubit count"
        );
        let sv = StateVector::from_circuit(&circuit).unwrap();
        let ours = sv.amplitudes();
        assert_eq!(ours.len(), theirs.len(), "{name}: dimension");
        let distance = match case["compare"].as_str().unwrap() {
            "exact" => distance_exact(ours, &theirs),
            "global_phase" => distance_up_to_global_phase(ours, &theirs),
            other => panic!("{name}: unknown comparison {other:?}"),
        };
        if distance >= TOLERANCE {
            failures.push(format!("{name}: max deviation {distance:e}"));
        }
    }
    assert!(
        failures.is_empty(),
        "mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}
