//! Parses OpenQASM 3 written by `qiskit.qasm3.dumps` and compares the result with Aer
//! (`fixtures/aer/m3_qasm.json`, `m3_qasm_constructs.json`, `m3_qasm_modifiers.json`
//! and `m3_qasm_controlled.json`, produced by `tools/gen_aer_fixtures.py`).

use num_complex::Complex64;
use qcore_ir::Op;
use qcore_qasm::{parse, to_qasm3};
use qcore_sim::StateVector;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    load_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m3_qasm.json"
    ))
}

fn load_file(path: &str) -> Value {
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

fn amplitudes(case: &Value) -> Vec<Complex64> {
    case["amplitudes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| Complex64::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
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

/// `input` parameters, `gate` definitions and multi-controlled phases, as written by
/// `qiskit.qasm3.dumps` (the `ctrl @` lines are rewritten from Qiskit's `mcphase`
/// calls, since Qiskit 2.6 writes no modifiers; see the generator).
#[test]
fn constructs_match_aer_and_round_trip() {
    let fixtures = load_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m3_qasm_constructs.json"
    ));
    let mut checked = 0;
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let qasm = case["qasm"].as_str().unwrap();
        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}"
        );
        // The export, with `input` declarations and `ctrl(n) @ p`, parses back unchanged.
        let text = to_qasm3(&circuit).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(parse(&text).unwrap(), circuit, "{name}\n{text}");

        let bound = match case["params"].as_array() {
            Some(values) => {
                // Values are listed in Qiskit's declaration order, so this checks indices.
                assert_eq!(circuit.num_params(), values.len(), "{name}");
                assert!(text.contains("input float[64] p0;"), "{name}");
                let values: Vec<f64> = values.iter().map(|v| v.as_f64().unwrap()).collect();
                circuit.bind(&values).unwrap()
            }
            None => {
                assert_eq!(circuit.num_params(), 0, "{name}");
                circuit.clone()
            }
        };
        if name.contains("custom_gate") {
            assert!(qasm.contains("\ngate "), "{name} defines no gate");
        }
        if name.contains("mcz") {
            let n = circuit.num_qubits();
            assert!(
                circuit
                    .ops()
                    .iter()
                    .any(|op| matches!(op, Op::Mcp { qubits, .. } if qubits.len() == n)),
                "{name}: no {n}-qubit Mcp"
            );
            assert!(text.contains(&format!("ctrl({}) @ p(", n - 1)), "{name}");
        }
        let sv = StateVector::from_circuit(&bound).unwrap();
        let d = distance_up_to_global_phase(sv.amplitudes(), &amplitudes(case));
        assert!(d < TOLERANCE, "{name}: deviation {d:e}");
        checked += 1;
    }
    assert_eq!(checked, 6);
}

/// Affine angle expressions as `qasm3.dumps` writes them, and `inv @`, `pow(k) @` and
/// `negctrl @` calls (Qiskit 2.6 writes no modifiers, so those call lines are Qiskit's
/// text rewritten; the references come from Qiskit's `inverse()`, `power()` and
/// `ctrl_state`, see the generator).
#[test]
fn affine_expressions_and_modifiers_match_aer() {
    let fixtures = load_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m3_qasm_modifiers.json"
    ));
    let mut checked = 0;
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let qasm = case["qasm"].as_str().unwrap();
        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}"
        );
        let bound = match case["params"].as_array() {
            Some(values) => {
                assert_eq!(circuit.num_params(), values.len(), "{name}");
                let values: Vec<f64> = values.iter().map(|v| v.as_f64().unwrap()).collect();
                circuit.bind(&values).unwrap()
            }
            None => circuit.clone(),
        };
        let sv = StateVector::from_circuit(&bound).unwrap();
        let d = distance_up_to_global_phase(sv.amplitudes(), &amplitudes(case));
        assert!(d < TOLERANCE, "{name}: deviation {d:e}");

        // The lowered circuit exports and parses back unchanged.
        let text = to_qasm3(&circuit).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(parse(&text).unwrap(), circuit, "{name}\n{text}");

        // The construct under test is really in the text.
        let needle = match name.split('_').next().unwrap() {
            "inv" => "inv @ ",
            "pow" => "pow(3) @ ",
            "negctrl" => "negctrl @ ",
            "u" => "ctrl @ u3",
            _ => " + ",
        };
        assert!(qasm.contains(needle), "{name}: no `{needle}`");
        checked += 1;
    }
    assert_eq!(checked, 7);
}

/// Controlled standard gates and the `gate mcphase…`, `mcx` and controlled-gate
/// definitions Qiskit writes for multi-controlled gates, exactly as `qasm3.dumps`
/// writes them (no line rewritten).
#[test]
fn qiskit_controlled_gates_and_mcphase_definitions_match_aer() {
    let fixtures = load_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m3_qasm_controlled.json"
    ));
    let mut checked = 0;
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let qasm = case["qasm"].as_str().unwrap();
        assert!(!qasm.contains("ctrl @"), "{name}: text was rewritten");
        if name.contains("mcphase") {
            assert!(
                qasm.contains("\ngate mcphase"),
                "{name}: no mcphase definition"
            );
        }
        let circuit = parse(qasm).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}"
        );
        let bound = match case["params"].as_array() {
            Some(values) => {
                assert_eq!(circuit.num_params(), values.len(), "{name}");
                let values: Vec<f64> = values.iter().map(|v| v.as_f64().unwrap()).collect();
                circuit.bind(&values).unwrap()
            }
            None => {
                assert_eq!(circuit.num_params(), 0, "{name}");
                circuit.clone()
            }
        };
        let sv = StateVector::from_circuit(&bound).unwrap();
        let d = distance_up_to_global_phase(sv.amplitudes(), &amplitudes(case));
        assert!(d < TOLERANCE, "{name}: deviation {d:e}");

        // The lowered circuit exports and parses back unchanged.
        let text = to_qasm3(&circuit).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(parse(&text).unwrap(), circuit, "{name}\n{text}");
        checked += 1;
    }
    assert_eq!(checked, 7);
}
