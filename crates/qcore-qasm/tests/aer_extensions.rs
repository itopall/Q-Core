//! Float variables, unary minus and `Index` (M21) against the Aer-based fixture
//! `fixtures/aer/m21_classical_extensions.json`, produced by `tools/gen_aer_fixtures.py`
//! (#327, `docs/classical-extensions.md` D5).
//!
//! The circuits are built here in Rust from the same definitions as the generator's (the
//! OpenQASM 3 forms come with the parser slice). Aer 0.17.2 runs neither `Float` nor
//! `Index`, so the references come from an outcome tree over Aer's density-matrix
//! segments with the generator's independent evaluator of the classical state:
//!
//! - [`DensityMatrix::outcome_average`] matches the final register probabilities, the
//!   averaged ρ and its Pauli expectations within 1e-10;
//! - shots on the state vector, MPS, density matrix and (Clifford cases) stabilizer
//!   backends match the probabilities within 5σ.

use num_complex::Complex64;
use qcore_ir::{
    BinaryOp::{self, *},
    Circuit, ClassicalType, Condition, Expr, Gate, Observable, Op, Target, UnaryOp,
};
use qcore_rt::run_on;
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, NoiseModel,
    PauliChannel, ReadoutError, SimOptions, StabilizerBackend, StabilizerState, StateVectorBackend,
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

/// The fixture's float and `Index` cases; the `*loop_*` cases need loop-variable angles
/// (`Angle::Loop`, the next slice of M21) and are read by their own test.
fn cases() -> Vec<Json> {
    let fixture = load();
    let all = fixture["cases"].as_array().expect("cases").clone();
    assert_eq!(all.len(), 15, "fixture cases");
    let cases: Vec<Json> = all
        .into_iter()
        .filter(|c| !c["name"].as_str().unwrap().contains("loop_"))
        .collect();
    assert_eq!(cases.len(), 9, "float and index cases");
    cases
}

// ---------------------------------------------------------------- the circuits

fn bin(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::binary(op, a, b)
}

fn not(e: Expr) -> Expr {
    Expr::unary(UnaryOp::LogicNot, e)
}

fn c(clbits: &[usize]) -> Expr {
    Expr::register(clbits.to_vec())
}

fn x(q: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target: q,
    }
}

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

fn store(target: Target, value: Expr) -> Op {
    Op::Store { target, value }
}

fn if_expr(condition: Expr, then_ops: Vec<Op>) -> Op {
    Op::IfElse {
        condition: Condition::expr(condition),
        then_ops,
        else_ops: vec![],
    }
}

fn encode(q: &mut Circuit) {
    q.ry(0.8, 0).unwrap().rz(0.5, 0).unwrap();
    q.cx(0, 1).unwrap().cx(0, 2).unwrap();
}

fn syndrome(q: &mut Circuit, syn: [usize; 2]) {
    q.reset(3).unwrap().reset(4).unwrap();
    q.cx(0, 3).unwrap().cx(1, 3).unwrap();
    q.cx(1, 4).unwrap().cx(2, 4).unwrap();
    q.measure(3, syn[0]).unwrap().measure(4, syn[1]).unwrap();
}

fn float(v: f64) -> Expr {
    Expr::float(v)
}

fn to_float(e: Expr) -> Expr {
    Expr::cast(ClassicalType::Float, e)
}

fn neg(e: Expr) -> Expr {
    Expr::unary(UnaryOp::Negate, e)
}

const PARITY_ANGLES: [f64; 3] = [0.9, 1.7, 2.4];
const MEAN_WEIGHTS: [f64; 3] = [0.5, 0.25, 0.125];

fn float_running_mean() -> Circuit {
    // q0..q3; c = clbits 0..2, out = clbit 3.
    let mut q = Circuit::new(4, 4);
    let acc = q.declare_float_var("acc", 0.0).unwrap();
    for (i, (angle, w)) in PARITY_ANGLES.into_iter().zip(MEAN_WEIGHTS).enumerate() {
        q.ry(angle, i).unwrap().measure(i, i).unwrap();
        q.push(store(
            Target::Var(acc),
            bin(
                Add,
                Expr::var(acc),
                bin(Mul, to_float(Expr::clbit(i)), float(w)),
            ),
        ))
        .unwrap();
    }
    let negated = q.declare_float_var("neg", 0.0).unwrap();
    q.push(store(Target::Var(negated), neg(Expr::var(acc))))
        .unwrap();
    q.push(if_expr(
        bin(Gt, Expr::var(acc), float(0.3)),
        vec![gate(Gate::Ry(1.2.into()), 3)],
    ))
    .unwrap();
    q.push(if_expr(
        bin(Lt, Expr::var(negated), float(-0.6)),
        vec![gate(Gate::Rx(0.7.into()), 3)],
    ))
    .unwrap();
    q.measure(3, 3).unwrap();
    q
}

fn float_while() -> Circuit {
    let mut q = Circuit::new(2, 2);
    let x = q.declare_float_var("x", 1.0).unwrap();
    let guard = bin(
        LogicAnd,
        bin(Lt, Expr::var(x), float(10.0)),
        not(Expr::clbit(0)),
    );
    q.while_loop(
        Condition::expr(guard),
        vec![
            Op::Reset { qubit: 0 },
            gate(Gate::Ry(1.3.into()), 0),
            Op::Measure { qubit: 0, clbit: 0 },
            store(Target::Var(x), bin(Mul, Expr::var(x), float(2.5))),
        ],
    )
    .unwrap();
    q.push(if_expr(
        bin(Gt, Expr::var(x), float(15.0)),
        vec![gate(Gate::Rx(0.8.into()), 1)],
    ))
    .unwrap();
    q.measure(1, 1).unwrap();
    q
}

/// The generator's `_float_checks`, in its order: every condition is true.
fn float_checks(q: &mut Circuit) -> (Vec<Expr>, qcore_ir::Var) {
    let x1 = Expr::var(q.declare_float_var("x1", 0.1).unwrap());
    let x2 = Expr::var(q.declare_float_var("x2", 0.2).unwrap());
    let three = Expr::var(q.declare_float_var("three", 3.0).unwrap());
    let zero = Expr::var(q.declare_float_var("zero", 0.0).unwrap());
    let big = Expr::var(q.declare_float_var("big", 1e308).unwrap());
    let nan_var = q.declare_float_var("nan", 0.0).unwrap();
    q.push(store(
        Target::Var(nan_var),
        bin(Div, zero.clone(), zero.clone()),
    ))
    .unwrap();
    let nan = Expr::var(nan_var);
    let trunc = Expr::var(q.declare_float_var("trunc", 2.9).unwrap());
    let flag = Expr::var(q.declare_var("flag", ClassicalType::Bool, 1).unwrap());
    let u8v = Expr::var(q.declare_var("u8", ClassicalType::Uint(8), 200).unwrap());
    let infinity = Expr::var(q.declare_float_var("infinity", f64::INFINITY).unwrap());
    let inf_sum = || bin(Add, infinity.clone(), float(f64::NEG_INFINITY));
    let uint4 = |e: Expr| Expr::cast(ClassicalType::Uint(4), e);
    let checks = vec![
        bin(Ne, bin(Add, x1.clone(), x2.clone()), float(0.3)),
        bin(
            Eq,
            bin(Add, x1.clone(), x2.clone()),
            float(0.30000000000000004),
        ),
        bin(
            Eq,
            bin(Mul, bin(Div, float(1.0), three.clone()), three),
            float(1.0),
        ),
        bin(Eq, bin(Sub, x2, x1.clone()), x1.clone()),
        bin(Lt, neg(x1.clone()), zero.clone()),
        bin(Eq, neg(zero.clone()), zero.clone()),
        bin(Gt, bin(Div, float(1.0), zero.clone()), big.clone()),
        bin(Lt, bin(Div, float(-1.0), zero.clone()), neg(big.clone())),
        bin(
            Lt,
            bin(Div, float(1.0), neg(zero.clone())),
            neg(big.clone()),
        ),
        bin(Ne, nan.clone(), nan.clone()),
        not(bin(Eq, nan.clone(), nan.clone())),
        not(bin(
            LogicOr,
            bin(Lt, nan.clone(), big.clone()),
            bin(Ge, nan.clone(), big.clone()),
        )),
        bin(Gt, bin(Mul, big.clone(), float(10.0)), big),
        bin(Gt, bin(Mul, float(2.5e-300), float(1e-10)), zero.clone()),
        bin(Eq, bin(Div, float(1e-320), float(1e10)), zero.clone()),
        Expr::cast(ClassicalType::Bool, nan),
        not(Expr::cast(ClassicalType::Bool, neg(zero.clone()))),
        Expr::cast(ClassicalType::Bool, x1),
        bin(Eq, uint4(trunc), Expr::uint(2)),
        bin(Eq, uint4(float(15.99)), Expr::uint(15)),
        bin(Eq, uint4(float(-0.5)), Expr::uint(0)),
        bin(
            Eq,
            Expr::cast(ClassicalType::Uint(8), to_float(u8v.clone())),
            u8v.clone(),
        ),
        bin(
            Eq,
            to_float(Expr::uint_of(54, (1 << 53) + 1)),
            float(9_007_199_254_740_992.0),
        ),
        bin(Eq, to_float(flag), float(1.0)),
        bin(Eq, bin(Div, to_float(u8v), float(8.0)), float(25.0)),
        bin(Eq, bin(Div, float(1.0), zero.clone()), float(f64::INFINITY)),
        bin(
            Eq,
            bin(Div, float(-1.0), zero.clone()),
            float(f64::NEG_INFINITY),
        ),
        bin(Eq, bin(Div, float(1.0), infinity.clone()), zero),
        bin(Ne, inf_sum(), inf_sum()),
    ];
    let x1 = qcore_ir::Var(0);
    (checks, x1)
}

fn float_semantics() -> Circuit {
    let mut scratch = Circuit::new(1, 0);
    let count = float_checks(&mut scratch).0.len();
    let mut q = Circuit::new(1, count + 1);
    let (checks, x1) = float_checks(&mut q);
    for (k, condition) in checks.into_iter().enumerate() {
        q.push(if_expr(condition, vec![x(0)])).unwrap();
        q.measure(0, k).unwrap().reset(0).unwrap();
    }
    q.push(store(Target::Var(x1), neg(Expr::var(x1)))).unwrap();
    q.push(if_expr(bin(Eq, Expr::var(x1), float(-0.1)), vec![x(0)]))
        .unwrap();
    q.measure(0, count).unwrap();
    q
}

fn index_reads() -> Circuit {
    // q0..q4; c = clbits 0..2, k = clbit 3, out = clbit 4.
    let mut q = Circuit::new(5, 5);
    for (i, angle) in [0.9, 1.7, 2.4, 1.1].into_iter().enumerate() {
        q.ry(angle, i).unwrap();
    }
    for i in 0..4 {
        q.measure(i, i).unwrap();
    }
    let u = q.declare_var("u", ClassicalType::Uint(3), 0).unwrap();
    q.push(store(Target::Var(u), c(&[0, 1, 2]))).unwrap();
    q.push(store(
        Target::Index(u, Expr::uint(0)),
        not(Expr::index(Expr::var(u), Expr::uint(0))),
    ))
    .unwrap();
    let at = || {
        bin(
            Add,
            Expr::cast(ClassicalType::Uint(2), c(&[3])),
            Expr::uint(1),
        )
    };
    q.push(store(Target::Index(u, at()), Expr::bool(true)))
        .unwrap();
    q.push(if_expr(
        Expr::index(c(&[0, 1, 2]), at()),
        vec![gate(Gate::Ry(0.9.into()), 4)],
    ))
    .unwrap();
    q.push(if_expr(
        Expr::index(Expr::var(u), Expr::uint(2)),
        vec![gate(Gate::Rx(0.6.into()), 4)],
    ))
    .unwrap();
    q.push(if_expr(
        bin(Eq, Expr::var(u), Expr::uint(7)),
        vec![gate(Gate::Rz(0.5.into()), 4), gate(Gate::H, 4)],
    ))
    .unwrap();
    q.push(store(
        Target::Clbit(0),
        Expr::index(Expr::var(u), Expr::uint(1)),
    ))
    .unwrap();
    q.measure(4, 4).unwrap();
    q
}

fn index_decoder() -> Circuit {
    let mut q = Circuit::new(5, 2);
    encode(&mut q);
    q.rx(1.2, 1).unwrap();
    syndrome(&mut q, [0, 1]);
    let s0 = || Expr::index(c(&[0, 1]), Expr::uint(0));
    let s1 = || Expr::index(c(&[0, 1]), Expr::uint(1));
    q.push(if_expr(bin(LogicAnd, s0(), not(s1())), vec![x(0)]))
        .unwrap();
    q.push(if_expr(bin(LogicAnd, s0(), s1()), vec![x(1)]))
        .unwrap();
    q.push(if_expr(bin(LogicAnd, not(s0()), s1()), vec![x(2)]))
        .unwrap();
    q
}

fn build(name: &str) -> Circuit {
    match name {
        "float_running_mean" | "float_running_mean_readout_depolarizing" => float_running_mean(),
        "float_while" | "float_while_damping_pauli" => float_while(),
        "float_semantics" => float_semantics(),
        "index_reads" | "index_reads_depolarizing" => index_reads(),
        "index_decoder" | "index_decoder_depolarizing" => index_decoder(),
        other => panic!("no builder for {other}"),
    }
}

#[test]
fn every_case_has_a_builder_with_the_fixture_sizes() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let circuit = build(name);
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
        check_outcome_average(name, &build(name), &case);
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
        let circuit = build(name);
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

/// The OpenQASM 3 text Qiskit's `qasm3.dumps` wrote for each case, read by `parse`, is
/// the circuit the Rust builder makes: it matches the reference like the builder's
/// does, gives the same counts for a seed on every backend, and `to_qasm3` writes it
/// back to text that parses to the same circuit.
#[test]
fn parsed_qiskit_text_matches_the_reference_and_the_builders() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let parsed = qcore_qasm::parse(case["qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        check_outcome_average(name, &parsed, &case);
        let built = build(name);
        let mut backends: Vec<Box<dyn Backend>> = vec![
            Box::new(StateVectorBackend::default()),
            Box::new(MpsBackend::default()),
            Box::new(DensityMatrixBackend::default()),
        ];
        if StabilizerState::check_clifford(&built).is_ok() {
            backends.push(Box::new(StabilizerBackend::default()));
        }
        for backend in &backends {
            let a = run_on(backend.as_ref(), &parsed, 500, 17).unwrap();
            let b = run_on(backend.as_ref(), &built, 500, 17).unwrap();
            assert_eq!(a, b, "{name} on {}", backend.name());
        }
        // `to_qasm3` writes one register `c` of every clbit, so a program that reads one
        // of several registers whole (`u = c;` beside `k` and `out`) has no name for it.
        let text = match qcore_qasm::to_qasm3(&parsed) {
            Err(e) if name.starts_with("index_reads") => {
                assert!(e.message.contains("whole register"), "{name}: {e}");
                continue;
            }
            text => text.unwrap_or_else(|e| panic!("{name}: {e}")),
        };
        let again = qcore_qasm::parse(&text).unwrap_or_else(|e| panic!("{name}: {e}\n{text}"));
        assert_eq!(qcore_qasm::to_qasm3(&again).unwrap(), text, "{name}");
        check_outcome_average(name, &again, &case);
    }
}
