//! `for` loop variables in gate angles (M21, `Angle::Loop`) against the Aer fixture
//! `fixtures/aer/m21_classical_extensions.json`, produced by `tools/gen_aer_fixtures.py`
//! (#327, `docs/classical-extensions.md` D5).
//!
//! The circuits are built here in Rust from the same definitions as the generator's (the
//! OpenQASM 3 forms come with the parser slice). Aer 0.17.2 runs loop-parameter angles,
//! so these references are Aer's own outcome tree:
//!
//! - [`DensityMatrix::outcome_average`] matches the final register probabilities, the
//!   averaged ρ and its Pauli expectations within 1e-10;
//! - shots on the state vector, MPS and density matrix backends match the probabilities
//!   within 5σ (the stabilizer refuses loop angles, D3).

use num_complex::Complex64;
use qcore_ir::{Angle, Circuit, Condition, Gate, LoopRange, Observable, Op};
use qcore_qasm::to_qasm3;
use qcore_rt::run_on;
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, NoiseModel,
    PauliChannel, ReadoutError, SimError, SimOptions, StabilizerBackend, StateVectorBackend,
};
use serde_json::Value as Json;

fn load() -> Json {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m21_classical_extensions.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}

fn channel(entry: &Json, num_qubits: usize) -> PauliChannel {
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
fn noise_model(spec: &Json) -> Option<NoiseModel> {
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

fn matrix(value: &Json) -> Vec<Complex64> {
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

/// The fixture's loop-angle cases; the float and `Index` cases are read by
/// `aer_extensions.rs`.
fn cases() -> Vec<Json> {
    let fixture = load();
    let all = fixture["cases"].as_array().expect("cases").clone();
    assert_eq!(all.len(), 15, "fixture cases");
    let cases: Vec<Json> = all
        .into_iter()
        .filter(|c| c["name"].as_str().unwrap().contains("loop_"))
        .collect();
    assert_eq!(cases.len(), 6, "loop-angle cases");
    cases
}

// ---------------------------------------------------------------- the circuits

/// `offset + coeff × v` of the `For` `up` levels out.
fn lv(up: u8, coeff: f64, offset: f64) -> Angle {
    Angle::Loop { up, coeff, offset }
}

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

fn range(start: i64, stop: i64, step: i64) -> LoopRange {
    LoopRange { start, stop, step }
}

/// `ry(0.1 + 0.3 i)` and `cp(0.2 i - 0.5)` over `range(3)`, then `rz(0.25 j)` over
/// `range(1, 6, 2)`.
fn loop_angles() -> Circuit {
    let mut c = Circuit::new(2, 2);
    c.h(1).unwrap();
    c.for_loop(
        range(0, 3, 1),
        vec![
            gate(Gate::Ry(lv(0, 0.3, 0.1)), 0),
            Op::Mcp {
                qubits: vec![0, 1],
                lambda: lv(0, 0.2, -0.5),
            },
        ],
    )
    .unwrap();
    c.for_loop(range(1, 6, 2), vec![gate(Gate::Rz(lv(0, 0.25, 0.0)), 1)])
        .unwrap();
    c.h(1).unwrap();
    c.measure(0, 0).unwrap().measure(1, 1).unwrap();
    c
}

/// `rz(0.5 i + 0.25 j - 1)` as two `rz`s (the constant joins the first loop term),
/// `u(i, 0.1, j)` as `rz(0.1)·ry(i)·rz(j)` (Qiskit's `U` up to a global phase), `cx`.
fn nested_loop_angles() -> Circuit {
    let mut c = Circuit::new(2, 2);
    c.h(0).unwrap();
    let inner = vec![
        gate(Gate::Rz(lv(1, 0.5, -1.0)), 0),
        gate(Gate::Rz(lv(0, 0.25, 0.0)), 0),
        gate(Gate::Rz(lv(0, 1.0, 0.0)), 0),
        gate(Gate::Ry(lv(1, 1.0, 0.0)), 0),
        gate(Gate::Rz(Angle::Value(0.1)), 0),
        Op::Cx {
            control: 0,
            target: 1,
        },
    ];
    c.for_loop(
        range(0, 2, 1),
        vec![Op::For {
            range: range(1, 4, 2),
            body: inner,
        }],
    )
    .unwrap();
    c.measure(0, 0).unwrap().measure(1, 1).unwrap();
    c
}

/// `rx(th + 2 i)` as `rx(th)·rx(2 i)`, and `rz(0.7 i)`, over `range(2)`; `th` an
/// `input` parameter.
fn loop_angle_input() -> Circuit {
    let mut c = Circuit::new(1, 1);
    c.h(0).unwrap();
    c.for_loop(
        range(0, 2, 1),
        vec![
            gate(Gate::Rx(Angle::param(0)), 0),
            gate(Gate::Rx(lv(0, 2.0, 0.0)), 0),
            gate(Gate::Rz(lv(0, 0.7, 0.0)), 0),
        ],
    )
    .unwrap();
    c.measure(0, 0).unwrap();
    c
}

/// Up to four attempts at `ry(0.4 + 0.3 i)`; a 1 breaks out, a failure turns q1.
fn loop_angle_break() -> Circuit {
    let mut c = Circuit::new(2, 2);
    c.for_loop(
        range(0, 4, 1),
        vec![
            Op::Reset { qubit: 0 },
            gate(Gate::Ry(lv(0, 0.3, 0.4)), 0),
            Op::Measure { qubit: 0, clbit: 0 },
            Op::IfElse {
                condition: Condition::bit(0, true),
                then_ops: vec![Op::Break],
                else_ops: vec![],
            },
        ],
    )
    .unwrap();
    c.if_else(
        Condition::bit(0, false),
        vec![gate(Gate::Rx(Angle::Value(0.8)), 1)],
        vec![],
    )
    .unwrap();
    c.measure(1, 1).unwrap();
    c
}

/// The circuit of a case, its `input` values bound.
fn build(case: &Json) -> Circuit {
    let circuit = match case["name"].as_str().unwrap() {
        "loop_angles" | "loop_angles_depolarizing" => loop_angles(),
        "nested_loop_angles" => nested_loop_angles(),
        "loop_angle_input" => loop_angle_input(),
        "loop_angle_break" | "loop_angle_break_damping_pauli" => loop_angle_break(),
        other => panic!("no builder for {other}"),
    };
    circuit.bind(&values(case)).unwrap()
}

/// The values the case binds its `input` parameters to.
fn values(case: &Json) -> Vec<f64> {
    case["values"]
        .as_array()
        .map(|v| v.iter().map(|x| x.as_f64().unwrap()).collect())
        .unwrap_or_default()
}

#[test]
fn every_case_has_a_builder_with_the_fixture_sizes() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        assert!(
            case["aer"].as_bool().unwrap(),
            "{name}: Aer runs loop angles"
        );
        let circuit = build(&case);
        assert_eq!(
            circuit.num_qubits() as u64,
            case["num_qubits"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            circuit.num_clbits() as u64,
            case["num_clbits"].as_u64().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn outcome_average_matches_aer_exactly() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        check_outcome_average(name, &build(&case), &case);
    }
}

fn check_outcome_average(name: &str, circuit: &Circuit, case: &Json) {
    {
        let circuit = circuit.clone();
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
            for (k, v) in want {
                let ours = avg
                    .registers
                    .iter()
                    .find(|(b, _)| &key(b) == k)
                    .map_or(0.0, |(_, p)| *p);
                assert!((ours - v.as_f64().unwrap()).abs() < 1e-10, "{name}: P({k})");
            }
            let aer_dropped = case["dropped"].as_f64().unwrap();
            assert!(
                (avg.dropped - aer_dropped).abs() < 1e-14,
                "{name}: dropped {} vs Aer {aer_dropped}",
                avg.dropped
            );
            assert!(
                (total + avg.dropped - 1.0).abs() < 1e-10,
                "{name}: total {total}"
            );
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
            let has_while = {
                let mut found = false;
                circuit.visit_ops(&mut |op| found |= matches!(op, Op::While { .. }));
                found
            };
            if !has_while {
                assert_eq!(avg.dropped, 0.0, "{name}");
            }
        }
    }
}

#[test]
fn shots_match_aer_within_five_sigma() {
    let shots = 20_000;
    for (i, case) in cases().into_iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let circuit = build(&case);
        let noise = noise_model(&case["noise"]);
        // The stabilizer refuses a loop angle when it compiles, whatever its value.
        assert!(matches!(
            run_on(&StabilizerBackend::default(), &circuit, 10, 1),
            Err(SimError::NotClifford { .. })
        ));
        let backends: Vec<(&str, Box<dyn Backend>)> = vec![
            (
                "statevector",
                Box::new(match &noise {
                    Some(m) => StateVectorBackend::default().with_noise(m.clone()),
                    None => StateVectorBackend::default(),
                }),
            ),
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
        let want = case["probabilities"].as_object().unwrap();
        for (name_b, backend) in backends {
            let counts = run_on(backend.as_ref(), &circuit, shots, 200 + i as u64).unwrap();
            for (k, v) in want {
                let p = v.as_f64().unwrap();
                let got = counts.get(k) as f64 / shots as f64;
                let sigma = (p * (1.0 - p) / shots as f64).sqrt();
                assert!(
                    (got - p).abs() <= 5.0 * sigma + 1e-9,
                    "{name} on {name_b}: P({k}) {got} vs {p}"
                );
            }
            for (k, n) in counts.iter() {
                assert!(
                    want.contains_key(k) || n == 0,
                    "{name} on {name_b}: unexpected {k}"
                );
            }
        }
    }
}

/// A loop whose value a gate angle reads is `_loop_i_<d>`, `d` its nesting depth; the
/// angle reads `offset + coeff*_loop_i_<d>` (`docs/classical-extensions.md` D4).
#[test]
fn export_names_each_loop_variable_by_its_depth() {
    assert_eq!(
        to_qasm3(&loop_angles()).unwrap(),
        "OPENQASM 3.0;
include \"stdgates.inc\";
bit[2] c;
qubit[2] q;
h q[1];
for int _loop_i_0 in [0:2] {
  ry(0.1 + 0.3*_loop_i_0) q[0];
  cp(-0.5 + 0.2*_loop_i_0) q[0], q[1];
}
for int _loop_i_0 in [1:2:5] {
  rz(0.25*_loop_i_0) q[1];
}
h q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"
    );
    // Nested: the inner loop's value is `_loop_i_1`, the outer one's `_loop_i_0`; a loop
    // whose value no angle reads stays `_`.
    let text = to_qasm3(&nested_loop_angles()).unwrap();
    assert!(
        text.contains(
            "for int _loop_i_0 in [0:1] {
  for int _loop_i_1 in [1:2:3] {
    rz(-1.0 + 0.5*_loop_i_0) q[0];
    rz(0.25*_loop_i_1) q[0];
    rz(_loop_i_1) q[0];
    ry(_loop_i_0) q[0];
"
        ),
        "{text}"
    );
    let mut c = Circuit::new(1, 0);
    c.for_loop(
        range(0, 2, 1),
        vec![Op::For {
            range: range(0, 3, 1),
            body: vec![gate(Gate::Rx(lv(1, 2.0, 0.0)), 0)],
        }],
    )
    .unwrap();
    assert!(to_qasm3(&c).unwrap().contains(
        "for int _loop_i_0 in [0:1] {\n  for int _ in [0:2] {\n    rx(2.0*_loop_i_0) q[0];"
    ));
    assert_eq!(qcore_qasm::parse(&to_qasm3(&c).unwrap()).unwrap(), c);
}

/// The OpenQASM 3 text Qiskit's `qasm3.dumps` wrote for each case, read by `parse`, is
/// the circuit the Rust builder makes: it matches the reference like the builder's
/// does, gives the same counts for a seed on every backend, and `to_qasm3` writes it
/// back to text that parses to the same circuit.
#[test]
fn parsed_qiskit_text_matches_the_reference_and_the_builders() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let parsed = qcore_qasm::parse(case["qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .bind(&values(&case))
            .unwrap();
        check_outcome_average(name, &parsed, &case);
        let built = build(&case);
        let backends: Vec<Box<dyn Backend>> = vec![
            Box::new(StateVectorBackend::default()),
            Box::new(MpsBackend::default()),
            Box::new(DensityMatrixBackend::default()),
        ];
        for backend in &backends {
            let a = run_on(backend.as_ref(), &parsed, 500, 17).unwrap();
            let b = run_on(backend.as_ref(), &built, 500, 17).unwrap();
            assert_eq!(a, b, "{name} on {}", backend.name());
        }
        let text = qcore_qasm::to_qasm3(&parsed).unwrap_or_else(|e| panic!("{name}: {e}"));
        let again = qcore_qasm::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}\n{text}"));
        // The unbound text with its parameter writes back as it reads, too.
        let unbound = qcore_qasm::parse(case["qasm"].as_str().unwrap()).unwrap();
        let unbound_text = qcore_qasm::to_qasm3(&unbound).unwrap();
        assert_eq!(
            qcore_qasm::to_qasm3(&qcore_qasm::parse(&unbound_text).unwrap()).unwrap(),
            unbound_text,
            "{name}"
        );
        assert_eq!(qcore_qasm::to_qasm3(&again).unwrap(), text, "{name}");
        check_outcome_average(name, &again, &case);
    }
}
