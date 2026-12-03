//! Noisy runs (quantum trajectories) against Aer's exact noisy distributions
//! (`fixtures/aer/m5_noise.json`, produced by `tools/gen_aer_fixtures.py` with Qiskit's
//! own `depolarizing_error`, `pauli_error`, `amplitude_damping_error`,
//! `phase_damping_error`, `thermal_relaxation_error` and `ReadoutError`). Q-Core rebuilds each
//! noise model from the fixture's parameters with its own constructors, so the test
//! also checks that the conventions agree.
//!
//! `fixtures/aer/noise_rules.json` adds errors per gate name and qubits, two-qubit
//! Kraus errors and thermal relaxation with an excited-state population (#66), run on
//! the state vector and MPS backends.
//!
//! `fixtures/aer/m8_density_matrix.json` gives, for the same circuits without
//! measurements (and one with mid-circuit resets), Aer's exact density matrix,
//! outcome probabilities and Pauli expectations, which the density-matrix backend
//! (M8) must reproduce within 1e-10.
//!
//! `fixtures/aer/m9_noise_parity.json` (M9) replays each noise spec on Aer call by
//! call: errors on the same gate compose in the order added, qubit-specific chains
//! replace the default chain, errors on `measure` (before) and `reset` (after),
//! per-qubit readout errors, three-qubit Pauli errors on `mcphase`, ideal errors
//! ignored. Every backend must match within 5σ, the density matrix within 1e-10 where
//! the reference is Aer's density matrix itself.
//!
//! `fixtures/aer/delay_noise.json` runs circuits with `delay` ops, written by Qiskit's
//! `qasm3.dumps`, under errors named `delay` and thermal relaxation over each delay's
//! duration (Aer's `RelaxationNoisePass`), with the same 5σ and 1e-10 checks.
//!
//! `fixtures/aer/estimator.json` gives, for the shot-based estimator
//! (`qcore_rt::estimate_with_noise`), the exact mean and per-shot variance of each
//! measured group under the same noise, from Aer's density matrix.

use num_complex::Complex64;
use qcore_ir::Observable;
use qcore_qasm::parse;
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, NoiseModel,
    PauliChannel, QuantumError, ReadoutError, SimError, SimOptions, StabilizerBackend,
    StateVectorBackend, TwoQubitKrausChannel,
};
use serde_json::Value;

const SHOTS: usize = 40_000;

fn load() -> Value {
    load_file("m5_noise.json")
}

fn load_file(name: &str) -> Value {
    let path = format!("{}/../../fixtures/aer/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn channel(entry: &Value, num_qubits: usize) -> PauliChannel {
    if let Some(p) = entry["depolarizing"].as_f64() {
        return PauliChannel::depolarizing(num_qubits, p).unwrap();
    }
    let terms: Vec<(String, f64)> = entry["pauli"]
        .as_object()
        .expect("pauli terms")
        .iter()
        .map(|(label, p)| (label.clone(), p.as_f64().unwrap()))
        .collect();
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, p)| (l.as_str(), *p)).collect();
    PauliChannel::new(&refs).unwrap()
}

/// The fixture's one-qubit Kraus channel, if it names one.
fn kraus(entry: &Value) -> Option<KrausChannel> {
    if let Some(g) = entry["amplitude_damping"].as_f64() {
        return Some(KrausChannel::amplitude_damping(g).unwrap());
    }
    if let Some(l) = entry["phase_damping"].as_f64() {
        return Some(KrausChannel::phase_damping(l).unwrap());
    }
    let t = entry["thermal_relaxation"].as_array()?;
    let t: Vec<f64> = t.iter().map(|x| x.as_f64().unwrap()).collect();
    let p1 = t.get(3).copied().unwrap_or(0.0);
    Some(KrausChannel::thermal_relaxation_with_excited_population(t[0], t[1], t[2], p1).unwrap())
}

/// A rule's error from the fixture (see `quantum_error` in the generator).
fn quantum_error(entry: &Value) -> QuantumError {
    if let Some(k) = kraus(entry) {
        return k.into();
    }
    if let Some(ops) = entry["kraus2"].as_array() {
        let ops = ops
            .iter()
            .map(|k| {
                let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
                for (r, row) in k.as_array().unwrap().iter().enumerate() {
                    for (c, z) in row.as_array().unwrap().iter().enumerate() {
                        m[r][c] = Complex64::new(z[0].as_f64().unwrap(), z[1].as_f64().unwrap());
                    }
                }
                m
            })
            .collect();
        return TwoQubitKrausChannel::new(ops).unwrap().into();
    }
    if let Some(pair) = entry["product"].as_array() {
        let (a, b) = (kraus(&pair[0]).unwrap(), kraus(&pair[1]).unwrap());
        return TwoQubitKrausChannel::product(&a, &b).into();
    }
    let n = entry["num_qubits"].as_u64().map_or_else(
        || {
            entry["pauli"]
                .as_object()
                .and_then(|o| o.keys().next())
                .map_or(1, String::len)
        },
        |n| n as usize,
    );
    channel(entry, n).into()
}

fn noise_model(spec: &Value) -> NoiseModel {
    let mut model = NoiseModel::new();
    if let Some(k) = kraus(&spec["one_qubit"]) {
        model = model.with_one_qubit_kraus(k);
    } else if !spec["one_qubit"].is_null() {
        model = model
            .with_one_qubit_error(channel(&spec["one_qubit"], 1))
            .unwrap();
    }
    if !spec["two_qubit"].is_null() {
        model = model
            .with_two_qubit_error(channel(&spec["two_qubit"], 2))
            .unwrap();
    }
    for rule in spec["rules"].as_array().into_iter().flatten() {
        let gates: Vec<&str> = rule["gates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| g.as_str().unwrap())
            .collect();
        let qubits: Option<Vec<usize>> = rule["qubits"]
            .as_array()
            .map(|q| q.iter().map(|x| x.as_u64().unwrap() as usize).collect());
        model = model
            .with_gate_error(quantum_error(&rule["error"]), &gates, qubits.as_deref())
            .unwrap();
    }
    if let Some(r) = spec["readout"].as_array() {
        let (p10, p01) = (r[0].as_f64().unwrap(), r[1].as_f64().unwrap());
        model = model.with_readout_error(ReadoutError::new(p10, p01).unwrap());
    }
    for r in spec["qubit_readout"].as_array().into_iter().flatten() {
        let q = r[0].as_u64().unwrap() as usize;
        let (p10, p01) = (r[1].as_f64().unwrap(), r[2].as_f64().unwrap());
        model = model.with_readout_error_on(q, ReadoutError::new(p10, p01).unwrap());
    }
    for call in spec["delay_relaxation"].as_array().into_iter().flatten() {
        let qubits: Option<Vec<usize>> = call["qubits"]
            .as_array()
            .map(|q| q.iter().map(|x| x.as_u64().unwrap() as usize).collect());
        model = model
            .with_delay_relaxation(
                call["t1"].as_f64().unwrap(),
                call["t2"].as_f64().unwrap(),
                call["excited_state_population"].as_f64().unwrap(),
                qubits.as_deref(),
            )
            .unwrap();
    }
    if let Some(dt) = spec["dt"].as_f64() {
        model = model.with_dt(dt).unwrap();
    }
    model
}

#[test]
fn noisy_counts_match_aer_density_matrix_probabilities() {
    let fixtures = load();
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 9, "fixture cases");
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let model = noise_model(&case["noise"]);
        let counts = qcore_rt::run_with_noise(&circuit, SHOTS, 1000 + i as u64, &model).unwrap();
        let expected = case["probabilities"].as_object().unwrap();
        for (bits, seen) in counts.iter() {
            assert!(
                expected.contains_key(bits),
                "{name}: outcome {bits} has probability 0 in Aer but was seen {seen} times"
            );
        }
        for (bits, p) in expected {
            let p = p.as_f64().unwrap();
            let f = counts.get(bits) as f64 / SHOTS as f64;
            let sigma = (p * (1.0 - p) / SHOTS as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * sigma + 1e-12,
                "{name}: outcome {bits} frequency {f} vs Aer {p} (5σ = {})",
                5.0 * sigma
            );
        }
    }
}

#[test]
fn noiseless_model_matches_plain_runs() {
    // An empty model must not change the outcomes or the generator's stream.
    let fixtures = load();
    let circuit = parse(fixtures["cases"][3]["qasm"].as_str().unwrap()).unwrap();
    assert_eq!(
        qcore_rt::run_with_noise(&circuit, 500, 7, &NoiseModel::new()).unwrap(),
        qcore_rt::run(&circuit, 500, 7).unwrap()
    );
}

#[test]
fn noise_rules_match_aer_density_matrix_probabilities() {
    let fixtures = load_file("noise_rules.json");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 5, "fixture cases");
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let model = noise_model(&case["noise"]);
        let expected = case["probabilities"].as_object().unwrap();
        let backends: [(&str, Box<dyn Backend>); 2] = [
            (
                "statevector",
                Box::new(StateVectorBackend::default().with_noise(model.clone())),
            ),
            (
                "mps",
                Box::new(MpsBackend::default().with_noise(model.clone())),
            ),
        ];
        for (label, backend) in backends {
            let counts =
                qcore_rt::run_on(backend.as_ref(), &circuit, SHOTS, 3000 + i as u64).unwrap();
            for (bits, seen) in counts.iter() {
                assert!(
                    expected.contains_key(bits),
                    "{name} ({label}): outcome {bits} has probability 0 in Aer but was seen {seen} times"
                );
            }
            for (bits, p) in expected {
                let p = p.as_f64().unwrap();
                let f = counts.get(bits) as f64 / SHOTS as f64;
                let sigma = (p * (1.0 - p) / SHOTS as f64).sqrt();
                assert!(
                    (f - p).abs() <= 5.0 * sigma + 1e-12,
                    "{name} ({label}): outcome {bits} frequency {f} vs Aer {p} (5σ = {})",
                    5.0 * sigma
                );
            }
        }
    }
}

#[test]
fn shot_estimates_match_aer_density_matrix_moments() {
    let fixtures = load_file("estimator.json");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 5, "fixture cases");
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let terms: Vec<(String, f64)> = case["terms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t[0].as_str().unwrap().to_owned(), t[1].as_f64().unwrap()))
            .collect();
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
        let observable = Observable::from_labels(&refs).unwrap();
        let model = noise_model(&case["noise"]);
        let e =
            qcore_rt::estimate_with_noise(&circuit, &observable, SHOTS, 2000 + i as u64, &model)
                .unwrap();
        assert_eq!(e.groups as u64, case["groups"].as_u64().unwrap(), "{name}");
        let variance: f64 = case["group_variances"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .sum::<f64>()
            / SHOTS as f64;
        let sigma = variance.sqrt();
        let mean = case["mean"].as_f64().unwrap();
        assert!(
            (e.value - mean).abs() <= 5.0 * sigma + 1e-12,
            "{name}: estimate {} vs Aer mean {mean} (5σ = {})",
            e.value,
            5.0 * sigma
        );
        // At 40 000 shots the sample variance is within a few percent of the exact one.
        assert!(
            (e.std_error / sigma - 1.0).abs() < 0.05,
            "{name}: std_error {} vs Aer {sigma}",
            e.std_error
        );
        if case["noise"].as_object().unwrap().is_empty() {
            let exact = case["exact_noiseless"].as_f64().unwrap();
            assert!((mean - exact).abs() < 1e-10, "{name}");
            assert!(
                (qcore_rt::expectation(&circuit, &observable).unwrap() - exact).abs() < 1e-10,
                "{name}"
            );
        }
    }
}

/// Q-Core's outcome probabilities after the fixture's readout confusion (each bit
/// misread independently), keyed like Aer's (highest qubit first).
/// The diagonal after each qubit's readout confusion: its per-qubit error (the last
/// one set, ideal ones ignored), else the all-qubit error, else none.
fn read_probabilities(diag: &[f64], n: usize, spec: &Value) -> Vec<f64> {
    let matrix = |p10: f64, p01: f64| [[1.0 - p10, p10], [p01, 1.0 - p01]];
    let mut confusion = vec![[[1.0, 0.0], [0.0, 1.0]]; n];
    if let Some(r) = spec["readout"].as_array() {
        confusion.fill(matrix(r[0].as_f64().unwrap(), r[1].as_f64().unwrap()));
    }
    for r in spec["qubit_readout"].as_array().into_iter().flatten() {
        let (p10, p01) = (r[1].as_f64().unwrap(), r[2].as_f64().unwrap());
        if p10 != 0.0 || p01 != 0.0 {
            confusion[r[0].as_u64().unwrap() as usize] = matrix(p10, p01);
        }
    }
    let mut out = vec![0.0; diag.len()];
    for (t, &p) in diag.iter().enumerate() {
        for (read, slot) in out.iter_mut().enumerate() {
            let w: f64 = (0..n)
                .map(|q| confusion[q][t >> q & 1][read >> q & 1])
                .product();
            *slot += p * w;
        }
    }
    out
}

#[test]
fn density_matrices_match_aer_exactly() {
    let fixtures = load_file("m8_density_matrix.json");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 15, "fixture cases");
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let n = case["num_qubits"].as_u64().unwrap() as usize;
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let model = noise_model(&case["noise"]);
        let want: Vec<Complex64> = case["density_matrix"]
            .as_array()
            .unwrap()
            .iter()
            .map(|z| Complex64::new(z[0].as_f64().unwrap(), z[1].as_f64().unwrap()))
            .collect();
        for options in [SimOptions::default(), SimOptions::PLAIN] {
            let mut dm = DensityMatrix::from_circuit_with(&circuit, Some(&model), options).unwrap();
            let d = dm
                .matrix()
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f64::max);
            assert!(d < 1e-10, "{name}: ρ differs from Aer by {d:e}");
            let probs = read_probabilities(&dm.probabilities(), n, &case["noise"]);
            let expected = case["probabilities"].as_object().unwrap();
            for (k, p) in probs.iter().enumerate() {
                let key = format!("{k:0n$b}");
                let aer = expected.get(&key).map_or(0.0, |v| v.as_f64().unwrap());
                assert!((p - aer).abs() < 1e-10, "{name}: P({key}) {p} vs Aer {aer}");
            }
            for e in case["expectations"].as_array().unwrap() {
                let label = e["label"].as_str().unwrap();
                let obs = Observable::from_labels(&[(label, 1.0)]).unwrap();
                let (ours, aer) = (dm.expectation(&obs).unwrap(), e["value"].as_f64().unwrap());
                assert!(
                    (ours - aer).abs() < 1e-10,
                    "{name}: <{label}> {ours} vs Aer {aer}"
                );
            }
        }
        // Counts from the backend (readout errors on the sampled bits) follow them.
        let mut measured = qcore_ir::Circuit::new(n, n);
        for op in circuit.ops() {
            measured.push(op.clone()).unwrap();
        }
        for q in 0..n {
            measured.measure(q, q).unwrap();
        }
        let backend = DensityMatrixBackend::default().with_noise(model.clone());
        let counts = qcore_rt::run_on(&backend, &measured, SHOTS, 5000 + i as u64).unwrap();
        assert_eq!(
            counts,
            qcore_rt::run_on(&backend, &measured, SHOTS, 5000 + i as u64).unwrap(),
            "{name}: counts repeat per seed"
        );
        let expected = case["probabilities"].as_object().unwrap();
        for (bits, p) in expected {
            let p = p.as_f64().unwrap();
            let f = counts.get(bits) as f64 / SHOTS as f64;
            let sigma = (p * (1.0 - p) / SHOTS as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * sigma + 1e-12,
                "{name}: outcome {bits} frequency {f} vs Aer {p}"
            );
        }
    }
}

/// Counts within 5σ of `expected`, and no outcome Aer gives probability 0.
fn assert_counts_match(
    counts: &qcore_rt::Counts,
    expected: &serde_json::Map<String, Value>,
    what: &str,
) {
    for (bits, seen) in counts.iter() {
        assert!(
            expected.contains_key(bits),
            "{what}: outcome {bits} has probability 0 in Aer but was seen {seen} times"
        );
    }
    for (bits, p) in expected {
        let p = p.as_f64().unwrap();
        let f = counts.get(bits) as f64 / SHOTS as f64;
        let sigma = (p * (1.0 - p) / SHOTS as f64).sqrt();
        assert!(
            (f - p).abs() <= 5.0 * sigma + 1e-12,
            "{what}: outcome {bits} frequency {f} vs Aer {p} (5σ = {})",
            5.0 * sigma
        );
    }
}

#[test]
fn noise_parity_matches_aer() {
    let fixtures = load_file("m9_noise_parity.json");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 10, "fixture cases");
    let stabilizer_cases = check_parity_cases(cases, 9000);
    assert!(
        stabilizer_cases >= 1,
        "a Clifford case runs on the stabilizer"
    );
    // Aer never applied a correlated readout error to one-qubit measurements, which is
    // why Q-Core leaves them out (D3).
    let probes = fixtures["aer_probes"].as_array().expect("probes");
    assert_eq!(probes[0]["applied"], Value::Bool(false));
}

#[test]
fn delay_noise_matches_aer() {
    let fixtures = load_file("delay_noise.json");
    let cases = fixtures["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 5, "fixture cases");
    let stabilizer_cases = check_parity_cases(cases, 9500);
    assert!(
        stabilizer_cases >= 1,
        "the Clifford case with Pauli errors on delays runs on the stabilizer"
    );
}

/// Runs every case on every backend (5σ against Aer's probabilities) and, where the
/// reference is Aer's density matrix, checks ρ within 1e-10. Returns how many cases the
/// stabilizer could run.
fn check_parity_cases(cases: &[Value], seed_base: u64) -> usize {
    let mut stabilizer_cases = 0;
    for (i, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let n = case["num_qubits"].as_u64().unwrap() as usize;
        let circuit = parse(case["qasm"].as_str().unwrap()).unwrap();
        let model = noise_model(&case["noise"]);
        let expected = case["probabilities"].as_object().unwrap();
        let seed = seed_base + i as u64;
        let backends: [(&str, Box<dyn Backend>); 3] = [
            (
                "statevector",
                Box::new(StateVectorBackend::default().with_noise(model.clone())),
            ),
            (
                "mps",
                Box::new(MpsBackend::default().with_noise(model.clone())),
            ),
            (
                "density_matrix",
                Box::new(DensityMatrixBackend::default().with_noise(model.clone())),
            ),
        ];
        for (label, backend) in backends {
            let counts = qcore_rt::run_on(backend.as_ref(), &circuit, SHOTS, seed).unwrap();
            assert_counts_match(&counts, expected, &format!("{name} ({label})"));
        }
        // The stabilizer takes the Clifford circuits with Pauli-only noise.
        let stabilizer = StabilizerBackend::default().with_noise(model.clone());
        match qcore_rt::run_on(&stabilizer, &circuit, SHOTS, seed) {
            Ok(counts) => {
                stabilizer_cases += 1;
                assert_counts_match(&counts, expected, &format!("{name} (stabilizer)"));
            }
            Err(SimError::NotClifford { .. } | SimError::UnsupportedNoise) => {}
            Err(e) => panic!("{name} (stabilizer): {e}"),
        }
        // Where the reference is Aer's density matrix itself (no errors on
        // measurements), ρ before the measurements matches it within 1e-10.
        if !case["measure_errors"].as_bool().unwrap() {
            let mut unitary = qcore_ir::Circuit::new(n, 0);
            for op in circuit.ops() {
                if !matches!(op, qcore_ir::Op::Measure { .. }) {
                    unitary.push(op.clone()).unwrap();
                }
            }
            let mut dm =
                DensityMatrix::from_circuit_with(&unitary, Some(&model), SimOptions::default())
                    .unwrap();
            let probs = read_probabilities(&dm.probabilities(), n, &case["noise"]);
            for (k, p) in probs.iter().enumerate() {
                let key = format!("{k:0n$b}");
                let aer = expected.get(&key).map_or(0.0, |v| v.as_f64().unwrap());
                assert!((p - aer).abs() < 1e-10, "{name}: P({key}) {p} vs Aer {aer}");
            }
        }
    }
    stabilizer_cases
}
