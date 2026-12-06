//! Classical feed-forward (M11) against Qiskit Aer: `fixtures/aer/m11_feed_forward.json`,
//! produced by `tools/gen_aer_fixtures.py` (#149).
//!
//! Each case is Qiskit's own `qasm3.dumps` text with `if` / `else` blocks
//! (teleportation, a repeat-until-success round, a three-qubit bit-flip code with
//! syndrome correction), noiseless and noisy, one with a readout error that a later
//! condition reads. The exact references come from a deferred-measurement twin run on
//! Aer's density matrix and checked in the generator against Aer's own shots:
//!
//! - [`DensityMatrix::outcome_average`] matches the final register probabilities, the
//!   averaged ρ and its Pauli expectations within 1e-10;
//! - where every outcome path is fixed by the register (no readout error), each path's
//!   state from a density-matrix shot matches the fixture's within 1e-10;
//! - shots on the state vector, MPS, density matrix and (Clifford cases) stabilizer
//!   backends match the probabilities within 5σ.

use num_complex::Complex64;
use qcore_ir::Observable;
use qcore_qasm::{parse, to_qasm3};
use qcore_rt::run_on;
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, NoiseModel,
    PauliChannel, ReadoutError, SeededRng, SimOptions, StabilizerBackend, StabilizerState,
    StateVectorBackend,
};
use serde_json::Value;

fn load() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m11_feed_forward.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}

fn channel(entry: &Value, num_qubits: usize) -> PauliChannel {
    if let Some(p) = entry["depolarizing"].as_f64() {
        return PauliChannel::depolarizing(num_qubits, p).unwrap();
    }
    let terms: Vec<(String, f64)> = entry["pauli"]
        .as_object()
        .expect("depolarizing or pauli")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect();
    let refs: Vec<(&str, f64)> = terms.iter().map(|(k, p)| (k.as_str(), *p)).collect();
    PauliChannel::new(&refs).unwrap()
}

/// The fixture's noise spec with Q-Core's constructors (M9 parity: the same calls as
/// the generator's Aer model).
fn noise_model(spec: &Value) -> Option<NoiseModel> {
    if spec.is_null() {
        return None;
    }
    let mut model = NoiseModel::new();
    let one = &spec["one_qubit"];
    if let Some(g) = one["amplitude_damping"].as_f64() {
        model = model.with_one_qubit_kraus(KrausChannel::amplitude_damping(g).unwrap());
    } else if !one.is_null() {
        model = model.with_one_qubit_error(channel(one, 1)).unwrap();
    }
    if !spec["two_qubit"].is_null() {
        model = model
            .with_two_qubit_error(channel(&spec["two_qubit"], 2))
            .unwrap();
    }
    if let Some(r) = spec["readout"].as_array() {
        let (p10, p01) = (r[0].as_f64().unwrap(), r[1].as_f64().unwrap());
        model = model.with_readout_error(ReadoutError::new(p10, p01).unwrap());
    }
    for key in spec.as_object().unwrap().keys() {
        assert!(
            ["one_qubit", "two_qubit", "readout"].contains(&key.as_str()),
            "unhandled noise key {key}"
        );
    }
    Some(model)
}

fn matrix(value: &Value) -> Vec<Complex64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|z| Complex64::new(z[0].as_f64().unwrap(), z[1].as_f64().unwrap()))
        .collect()
}

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// A register as a Qiskit bitstring: highest clbit first.
fn key(bits: &[bool]) -> String {
    bits.iter()
        .rev()
        .map(|&b| if b { '1' } else { '0' })
        .collect()
}

fn cases() -> Vec<Value> {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases").clone();
    assert_eq!(cases.len(), 11, "fixture cases");
    cases
}

#[test]
fn every_qiskit_export_parses() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let c = parse(case["qasm"].as_str().unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(c.num_qubits() as u64, case["num_qubits"].as_u64().unwrap());
        assert_eq!(c.num_clbits() as u64, case["num_clbits"].as_u64().unwrap());
        assert!(c.has_conditions(), "{name}");
        // Q-Core's own export of the parsed circuit reads back the same.
        assert_eq!(parse(&to_qasm3(&c).unwrap()).unwrap(), c, "{name}");
    }
}

#[test]
fn outcome_average_matches_aer_exactly() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let noise = noise_model(&case["noise"]);
        for options in [SimOptions::default(), SimOptions::PLAIN] {
            let mut avg =
                DensityMatrix::outcome_average(&circuit, noise.as_ref(), options).unwrap();
            let want = case["probabilities"].as_object().unwrap();
            let mut total = 0.0;
            for (bits, p) in &avg.registers {
                let aer = want.get(&key(bits)).map_or(0.0, |v| v.as_f64().unwrap());
                assert!(
                    (p - aer).abs() < 1e-10,
                    "{name}: P({}) {p} vs Aer {aer}",
                    key(bits)
                );
                total += p;
            }
            assert!((total - 1.0).abs() < 1e-10, "{name}: total {total}");
            for (k, v) in want {
                let ours = avg
                    .registers
                    .iter()
                    .find(|(b, _)| &key(b) == k)
                    .map_or(0.0, |(_, p)| *p);
                assert!((ours - v.as_f64().unwrap()).abs() < 1e-10, "{name}: P({k})");
            }
            let d = max_diff(avg.rho.matrix(), &matrix(&case["density_matrix"]));
            assert!(d < 1e-10, "{name}: averaged ρ differs from Aer by {d:e}");
            for e in case["expectations"].as_array().unwrap() {
                let label = e["label"].as_str().unwrap();
                let obs = Observable::from_labels(&[(label, 1.0)]).unwrap();
                let (ours, aer) = (
                    avg.rho.expectation(&obs).unwrap(),
                    e["value"].as_f64().unwrap(),
                );
                assert!(
                    (ours - aer).abs() < 1e-10,
                    "{name}: <{label}> {ours} vs Aer {aer}"
                );
            }
        }
    }
}

#[test]
fn each_outcome_path_leaves_aer_state() {
    let mut checked = 0;
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let Some(branches) = case["branches"].as_array() else {
            continue;
        };
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let noise = noise_model(&case["noise"]).unwrap_or_default();
        for branch in branches {
            let want_bits = branch["clbits"].as_str().unwrap();
            let want = matrix(&branch["density_matrix"]);
            // Shots until one takes this path; the register fixes the path here.
            let found = (0..2000).find_map(|seed| {
                let mut dm = DensityMatrix::zero(circuit.num_qubits()).unwrap();
                let bits = dm
                    .run_circuit_with_noise(&circuit, &noise, &mut SeededRng::new(seed))
                    .unwrap();
                (key(&bits) == want_bits).then(|| dm.matrix().to_vec())
            });
            let got = found.unwrap_or_else(|| panic!("{name}: no shot gave {want_bits}"));
            let d = max_diff(&got, &want);
            assert!(d < 1e-10, "{name} {want_bits}: ρ differs from Aer by {d:e}");
            checked += 1;
        }
    }
    assert!(checked >= 20, "paths checked: {checked}");
}

#[test]
fn shots_match_aer_within_five_sigma() {
    let shots = 20_000;
    for (i, case) in cases().into_iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let noise = noise_model(&case["noise"]);
        let with = |b: StateVectorBackend| match &noise {
            Some(m) => b.with_noise(m.clone()),
            None => b,
        };
        let mut backends: Vec<(&str, Box<dyn Backend>)> = vec![
            ("statevector", Box::new(with(StateVectorBackend::default()))),
            (
                "mps",
                Box::new(match &noise {
                    Some(m) => MpsBackend::default().with_noise(m.clone()),
                    None => MpsBackend::default(),
                }),
            ),
            (
                "density_matrix",
                Box::new(match &noise {
                    Some(m) => DensityMatrixBackend::default().with_noise(m.clone()),
                    None => DensityMatrixBackend::default(),
                }),
            ),
        ];
        if StabilizerState::check_clifford(&circuit).is_ok()
            && !noise.as_ref().is_some_and(NoiseModel::has_kraus)
        {
            backends.push((
                "stabilizer",
                Box::new(match &noise {
                    Some(m) => StabilizerBackend::default().with_noise(m.clone()),
                    None => StabilizerBackend::default(),
                }),
            ));
        }
        let want = case["probabilities"].as_object().unwrap();
        for (name_b, backend) in backends {
            let counts = run_on(backend.as_ref(), &circuit, shots, 100 + i as u64).unwrap();
            for (k, v) in want {
                let p = v.as_f64().unwrap();
                let got = counts.get(k) as f64 / shots as f64;
                let sigma = (p * (1.0 - p) / shots as f64).sqrt();
                assert!(
                    (got - p).abs() <= 5.0 * sigma + 1e-9,
                    "{name} on {name_b}: P({k}) {got} vs {p}"
                );
            }
            let seen: usize = counts.iter().map(|(_, n)| n).sum();
            assert_eq!(seen, shots);
            for (k, n) in counts.iter() {
                assert!(
                    want.contains_key(k) || n == 0,
                    "{name} on {name_b}: unexpected {k}"
                );
            }
        }
    }
}
