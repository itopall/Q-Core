//! Cross-checks Q-Core Trotter and phase-estimation circuits against Qiskit Aer references.
//!
//! Fixtures: `fixtures/aer/m13_variational.json`, produced by `tools/gen_aer_fixtures.py`.

use num_complex::Complex64;
use qcore_algo::{phase_estimation, trotter, TrotterOrder};
use qcore_ir::{Angle, Circuit, Observable, Op};
use qcore_qasm::parse;
use qcore_sim::{Backend, SeededRng, StateVector, StateVectorBackend};
use serde_json::Value;
use std::collections::BTreeMap;

const TOLERANCE: f64 = 1e-10;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m13_variational.json"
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
            let re = pair[0].as_f64().expect("real part");
            let im = pair[1].as_f64().expect("imaginary part");
            Complex64::new(re, im)
        })
        .collect()
}

fn parse_observable(case: &Value) -> Observable {
    let terms: Vec<(&str, f64)> = case["terms"]
        .as_array()
        .expect("terms array")
        .iter()
        .map(|entry| {
            let label = entry[0].as_str().expect("pauli label");
            let coeff = entry[1].as_f64().expect("pauli coeff");
            (label, coeff)
        })
        .collect();
    Observable::from_labels(&terms).expect("valid observable terms")
}

fn shift_op(op: &Op, offset: usize) -> Op {
    match op {
        Op::Gate { gate, target } => Op::Gate {
            gate: *gate,
            target: target + offset,
        },
        Op::Cx { control, target } => Op::Cx {
            control: control + offset,
            target: target + offset,
        },
        Op::Cz { a, b } => Op::Cz {
            a: a + offset,
            b: b + offset,
        },
        Op::Swap { a, b } => Op::Swap {
            a: a + offset,
            b: b + offset,
        },
        Op::Mcp { qubits, lambda } => Op::Mcp {
            qubits: qubits.iter().map(|&q| q + offset).collect(),
            lambda: *lambda,
        },
        Op::Barrier => Op::Barrier,
        Op::Delay { qubit, duration } => Op::Delay {
            qubit: qubit + offset,
            duration: *duration,
        },
        other => panic!("unexpected op in prep_qasm: {other:?}"),
    }
}

fn format_eval_key(value: usize, num_bits: usize) -> String {
    format!("{value:0num_bits$b}")
}

fn bits_to_key(bits: &[bool]) -> String {
    bits.iter()
        .rev()
        .map(|&b| if b { '1' } else { '0' })
        .collect()
}

#[test]
fn trotter_matches_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["trotter"].as_array().expect("trotter array");
    assert_eq!(cases.len(), 6, "expected 6 Trotter fixture cases");

    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let num_qubits = case["num_qubits"].as_u64().unwrap() as usize;
        let obs = parse_observable(case);
        assert_eq!(obs.num_qubits(), num_qubits, "{name}: observable width");

        let time = case["time"].as_f64().unwrap();
        let time_is_param = case["time_is_param"].as_bool().unwrap();
        let steps = case["steps"].as_u64().unwrap() as usize;
        let order = match case["order"].as_u64().unwrap() {
            1 => TrotterOrder::First,
            2 => TrotterOrder::Second,
            other => panic!("{name}: unknown Trotter order {other}"),
        };
        let identity_coeff = case["identity_coeff"].as_f64().unwrap();
        let prep_qasm = case["prep_qasm"].as_str().unwrap();
        let theirs = parse_amplitudes(case);

        let prep = parse(prep_qasm).unwrap_or_else(|e| panic!("{name}: parse prep_qasm: {e}"));
        assert_eq!(prep.num_qubits(), num_qubits, "{name}: prep qubit count");

        let evol = if time_is_param {
            trotter(&obs, Angle::param(0), steps, order).unwrap()
        } else {
            trotter(&obs, time, steps, order).unwrap()
        };

        let mut full = Circuit::new(num_qubits, 0);
        for op in prep.ops() {
            full.push(op.clone()).unwrap();
        }
        for op in evol.ops() {
            full.push(op.clone()).unwrap();
        }

        let bound = if time_is_param {
            full.bind(&[time]).unwrap()
        } else {
            full
        };

        let sv = StateVector::from_circuit(&bound).unwrap();
        let identity_phase = Complex64::from_polar(1.0, -identity_coeff * time);
        let ours: Vec<Complex64> = sv
            .amplitudes()
            .iter()
            .map(|&a| a * identity_phase)
            .collect();
        assert_eq!(ours.len(), theirs.len(), "{name}: state dimension");

        let max_diff = ours
            .iter()
            .zip(&theirs)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        if max_diff >= TOLERANCE {
            failures.push(format!("{name}: max amplitude deviation {max_diff:e}"));
        }
    }

    assert!(
        failures.is_empty(),
        "Trotter mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}

#[test]
fn qpe_exact_probabilities_match_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["qpe"].as_array().expect("qpe array");
    assert_eq!(cases.len(), 5, "expected 5 QPE fixture cases");

    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let m = case["num_evaluation"].as_u64().unwrap() as usize;
        let num_target = case["num_target"].as_u64().unwrap() as usize;
        let unitary = parse(case["unitary_qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse unitary_qasm: {e}"));
        let prep = parse(case["prep_qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse prep_qasm: {e}"));
        assert_eq!(unitary.num_qubits(), num_target, "{name}: unitary width");
        assert_eq!(prep.num_qubits(), num_target, "{name}: prep width");

        let qpe = phase_estimation(m, &unitary).unwrap();
        let mut full = Circuit::new(m + num_target, m);
        for op in prep.ops() {
            full.push(shift_op(op, m)).unwrap();
        }
        for op in qpe.ops() {
            full.push(op.clone()).unwrap();
        }

        let sv = StateVector::from_circuit(&full).unwrap();
        let eval_states = 1usize << m;
        let mask = eval_states - 1;
        let mut marginals = vec![0.0; eval_states];
        for (idx, a) in sv.amplitudes().iter().enumerate() {
            marginals[idx & mask] += a.norm_sqr();
        }

        let fixture_probs = case["probabilities"].as_object().unwrap();
        for (key, val) in fixture_probs {
            let expected = val.as_f64().unwrap();
            let eval_idx = usize::from_str_radix(key, 2).expect("binary key");
            let diff = (marginals[eval_idx] - expected).abs();
            if diff >= TOLERANCE {
                failures.push(format!(
                    "{name}: key {key} prob {} vs fixture {expected} (diff {diff:e})",
                    marginals[eval_idx]
                ));
            }
        }

        for (eval_idx, &p) in marginals.iter().enumerate() {
            let key = format_eval_key(eval_idx, m);
            if !fixture_probs.contains_key(&key) && p >= TOLERANCE {
                failures.push(format!(
                    "{name}: omitted key {key} has probability {p:e} >= {TOLERANCE:e}"
                ));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "QPE probability mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}

#[test]
fn qpe_shots_match_aer_fixtures() {
    let fixtures = load();
    let cases = fixtures["qpe"].as_array().expect("qpe array");
    assert_eq!(cases.len(), 5, "expected 5 QPE fixture cases");

    let backend = StateVectorBackend::default();
    let mut failures = Vec::new();

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let m = case["num_evaluation"].as_u64().unwrap() as usize;
        let num_target = case["num_target"].as_u64().unwrap() as usize;
        let shots = case["shots"].as_u64().unwrap() as usize;
        let seed = case["seed"].as_u64().unwrap();

        let unitary = parse(case["unitary_qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse unitary_qasm: {e}"));
        let prep = parse(case["prep_qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: parse prep_qasm: {e}"));

        let qpe = phase_estimation(m, &unitary).unwrap();
        let mut full = Circuit::new(m + num_target, m);
        for op in prep.ops() {
            full.push(shift_op(op, m)).unwrap();
        }
        for op in qpe.ops() {
            full.push(op.clone()).unwrap();
        }
        for j in 0..m {
            full.measure(j, j).unwrap();
        }

        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut rng = SeededRng::new(seed);
        backend
            .run_shots(&full, shots, &mut rng, &mut |bits| {
                *counts.entry(bits_to_key(bits)).or_insert(0) += 1;
            })
            .unwrap();

        let total: usize = counts.values().sum();
        assert_eq!(total, shots, "{name}: shot count mismatch");

        let fixture_probs = case["probabilities"].as_object().unwrap();
        for eval_idx in 0..(1usize << m) {
            let key = format_eval_key(eval_idx, m);
            let p = fixture_probs
                .get(&key)
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let count = counts.get(&key).copied().unwrap_or(0);

            if p == 0.0 {
                if count != 0 {
                    failures.push(format!("{name}: key {key} has p=0 but count={count}"));
                }
            } else if p < 1e-6 {
                if count > 3 {
                    failures.push(format!(
                        "{name}: key {key} has p={p:e} (< 1e-6) but count={count} > 3"
                    ));
                }
            } else {
                let expected = shots as f64 * p;
                let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
                let bound = 5.0 * sigma + 1.0;
                let diff = (count as f64 - expected).abs();
                if diff > bound {
                    failures.push(format!(
                        "{name}: key {key} count={count}, expected={expected:.2}, diff={diff:.2} > 5σ+1 ({bound:.2})"
                    ));
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "QPE shot mismatches vs Aer:\n{}",
        failures.join("\n")
    );
}
