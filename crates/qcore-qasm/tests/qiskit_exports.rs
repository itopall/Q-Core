//! Parses OpenQASM 3 written by `qiskit.qasm3.dumps` and compares the result with Aer
//! (`fixtures/aer/m3_qasm.json`, produced by `tools/gen_aer_fixtures.py`).

use num_complex::Complex64;
use qcore_qasm::{parse, to_qasm3};
use qcore_sim::StateVector;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m3_qasm.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn case<'a>(fixtures: &'a Value, name: &str) -> &'a Value {
    fixtures["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("fixture {name} missing"))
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

#[test]
fn every_unitary_export_matches_aer() {
    let fixtures = load();
    let mut checked = 0;
    for case in fixtures["cases"].as_array().unwrap() {
        let Some(amps) = case["amplitudes"].as_array() else {
            continue;
        };
        let name = case["name"].as_str().unwrap();
        let qasm = case["qasm"].as_str().unwrap();
        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}"
        );
        let theirs: Vec<Complex64> = amps
            .iter()
            .map(|p| Complex64::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();
        let sv = StateVector::from_circuit(&circuit).unwrap();
        let d = distance_up_to_global_phase(sv.amplitudes(), &theirs);
        assert!(d < TOLERANCE, "{name}: deviation {d:e}");

        // Q-Core's own export of the parsed circuit parses back to the same circuit.
        assert_eq!(
            parse(&to_qasm3(&circuit).unwrap()).unwrap(),
            circuit,
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(checked, 6);
}

#[test]
fn exported_bell_with_measurements_samples_correlated_bits() {
    let fixtures = load();
    let circuit = parse(case(&fixtures, "bell_measured")["qasm"].as_str().unwrap()).unwrap();
    assert_eq!((circuit.num_qubits(), circuit.num_clbits()), (2, 2));
    let counts = qcore_rt::run(&circuit, 4000, 3).unwrap();
    assert_eq!(counts.get("00") + counts.get("11"), 4000);
    assert!(counts.get("00") > 1800 && counts.get("11") > 1800);
}
