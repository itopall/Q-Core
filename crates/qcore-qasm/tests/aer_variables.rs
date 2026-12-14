//! Classical variables and expressions (M15) against the Aer-based fixture
//! `fixtures/aer/m15_classical_variables.json`, produced by `tools/gen_aer_fixtures.py`
//! (#211, `docs/classical-variables.md` D5).
//!
//! The circuits are built here in Rust (the OpenQASM 3 forms come later, when the parser
//! reads them) from the same definitions as the generator's. Aer 0.17.2 runs only the
//! cases that stay on clbits and registers; for the others the fixture's references come
//! from an outcome tree over Aer's density-matrix segments with an independent Python
//! evaluator of the classical state:
//!
//! - [`DensityMatrix::outcome_average`] matches the final register probabilities, the
//!   averaged ρ and its Pauli expectations within 1e-10;
//! - shots on the state vector, MPS, density matrix and (Clifford cases) stabilizer
//!   backends match the probabilities within 5σ.

use num_complex::Complex64;
use qcore_ir::{
    BinaryOp::{self, *},
    Case, Circuit, ClassicalType, Condition, Expr, Gate, Observable, Op, Target, UnaryOp, Value,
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
        "/../../fixtures/aer/m15_classical_variables.json"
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

fn cases() -> Vec<Json> {
    let fixture = load();
    let cases = fixture["cases"].as_array().expect("cases").clone();
    assert_eq!(cases.len(), 12, "fixture cases");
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

fn expr_conditions_bits() -> Circuit {
    // q0..q3, c = clbits 0..3, out = clbit 3.
    let mut q = Circuit::new(4, 4);
    let reg = || c(&[0, 1, 2]);
    q.ry(0.9, 0)
        .unwrap()
        .ry(1.7, 1)
        .unwrap()
        .ry(2.4, 2)
        .unwrap();
    for i in 0..3 {
        q.measure(i, i).unwrap();
    }
    let mut cond = |e: Expr, body: Vec<Op>| q.push(if_expr(e, body)).unwrap().num_qubits();
    cond(
        bin(LogicAnd, Expr::clbit(0), not(Expr::clbit(1))),
        vec![gate(Gate::Ry(0.5.into()), 3)],
    );
    cond(
        bin(Eq, bin(BitXor, reg(), Expr::uint(5)), Expr::uint(2)),
        vec![gate(Gate::Rx(1.1.into()), 3)],
    );
    cond(
        bin(Ge, reg(), Expr::uint(4)),
        vec![gate(Gate::Rz(0.7.into()), 3), gate(Gate::H, 3)],
    );
    cond(
        bin(
            LogicOr,
            bin(Ne, bin(BitAnd, reg(), Expr::uint(3)), Expr::uint(0)),
            bin(Lt, reg(), Expr::uint(2)),
        ),
        vec![gate(Gate::Ry(0.3.into()), 3)],
    );
    q.while_loop(
        Condition::expr(bin(Eq, reg(), Expr::uint(7))),
        vec![
            Op::Reset { qubit: 2 },
            gate(Gate::Ry(1.0.into()), 2),
            Op::Measure { qubit: 2, clbit: 2 },
        ],
    )
    .unwrap();
    q.push(if_expr(
        bin(Eq, bin(BitOr, reg(), Expr::uint(4)), Expr::uint(7)),
        vec![gate(Gate::Rx(0.4.into()), 3)],
    ))
    .unwrap();
    q.measure(3, 3).unwrap();
    q
}

fn store_register_expressions() -> Circuit {
    // q0..q2; c = clbits 0..1, d = clbits 2..3, out = clbit 4.
    let mut q = Circuit::new(3, 5);
    let (cc, d) = (c(&[0, 1]), c(&[2, 3]));
    q.ry(0.7, 1).unwrap();
    q.ry(1.1, 0).unwrap();
    q.measure(0, 0).unwrap().measure(1, 1).unwrap();
    q.push(store(
        Target::Register(vec![2, 3]),
        bin(BitXor, cc, Expr::uint(3)),
    ))
    .unwrap();
    q.push(store(
        Target::Clbit(1),
        bin(LogicAnd, Expr::clbit(0), Expr::clbit(1)),
    ))
    .unwrap();
    q.push(if_expr(
        bin(Eq, d.clone(), Expr::uint(3)),
        vec![gate(Gate::Ry(0.9.into()), 2)],
    ))
    .unwrap();
    q.push(if_expr(
        bin(LogicAnd, Expr::clbit(0), not(Expr::clbit(1))),
        vec![gate(Gate::Rx(1.3.into()), 2)],
    ))
    .unwrap();
    q.push(store(Target::Register(vec![2, 3]), Expr::uint_of(2, 2)))
        .unwrap();
    q.push(if_expr(
        bin(LogicAnd, bin(Eq, d, Expr::uint(2)), Expr::clbit(0)),
        vec![gate(Gate::Rz(0.8.into()), 2), gate(Gate::H, 2)],
    ))
    .unwrap();
    q.measure(2, 4).unwrap();
    q
}

fn running_parity() -> Circuit {
    // q0..q3; c = clbits 0..2, out = clbit 3.
    let mut q = Circuit::new(4, 4);
    let parity = q.declare_var("parity", ClassicalType::Bool, 0).unwrap();
    for (i, angle) in [0.9, 1.7, 2.4].into_iter().enumerate() {
        q.ry(angle, i).unwrap().measure(i, i).unwrap();
        q.push(store(
            Target::Var(parity),
            bin(BitXor, Expr::var(parity), Expr::clbit(i)),
        ))
        .unwrap();
    }
    q.push(if_expr(
        Expr::var(parity),
        vec![gate(Gate::Ry(1.2.into()), 3)],
    ))
    .unwrap();
    q.measure(3, 3).unwrap();
    q
}

fn counter_while() -> Circuit {
    let mut q = Circuit::new(2, 2);
    let n = q.declare_var("n", ClassicalType::Uint(3), 0).unwrap();
    let guard = bin(
        LogicAnd,
        bin(Lt, Expr::var(n), Expr::uint(3)),
        not(Expr::clbit(0)),
    );
    q.while_loop(
        Condition::expr(guard),
        vec![
            Op::Reset { qubit: 0 },
            gate(Gate::Ry(1.3.into()), 0),
            Op::Measure { qubit: 0, clbit: 0 },
            store(Target::Var(n), bin(Add, Expr::var(n), Expr::uint(1))),
        ],
    )
    .unwrap();
    q.push(if_expr(
        bin(Eq, Expr::var(n), Expr::uint(3)),
        vec![gate(Gate::Rx(0.8.into()), 1)],
    ))
    .unwrap();
    q.measure(1, 1).unwrap();
    q
}

fn stored_decoder() -> Circuit {
    let mut q = Circuit::new(5, 2);
    let d = q.declare_var("d", ClassicalType::Uint(2), 0).unwrap();
    encode(&mut q);
    q.rx(1.2, 1).unwrap();
    syndrome(&mut q, [0, 1]);
    q.push(store(Target::Var(d), c(&[0, 1]))).unwrap();
    q.switch_on(
        Value::Expr(Expr::var(d)),
        vec![
            Case::new(vec![1], vec![x(0)]),
            Case::new(vec![3], vec![x(1)]),
            Case::new(vec![2], vec![x(2)]),
        ],
        vec![],
    )
    .unwrap();
    q
}

fn counted_syndrome_rounds() -> Circuit {
    let mut q = Circuit::new(5, 2);
    let u2 = ClassicalType::Uint(2);
    let rounds = q.declare_var("rounds", u2, 0).unwrap();
    let d = q.declare_var("d", u2, 0).unwrap();
    encode(&mut q);
    // The round body, built on a scratch copy so its ops are the same as the straight
    // path: rx on q1, the syndrome, the corrections, the counter.
    let mut body = q.empty_like();
    body.rx(0.5, 1).unwrap();
    syndrome(&mut body, [0, 1]);
    body.push(store(Target::Var(d), c(&[0, 1]))).unwrap();
    for (value, qubit) in [(1, 0), (3, 1), (2, 2)] {
        body.push(if_expr(
            bin(Eq, Expr::var(d), Expr::uint(value)),
            vec![x(qubit)],
        ))
        .unwrap();
    }
    body.push(store(
        Target::Var(rounds),
        bin(Add, Expr::var(rounds), Expr::uint(1)),
    ))
    .unwrap();
    q.while_loop(
        Condition::expr(bin(Lt, Expr::var(rounds), Expr::uint(3))),
        body.ops().to_vec(),
    )
    .unwrap();
    q
}

/// Every operator of D2 on hand-computed values; every check is true, so each turns q0,
/// which is measured into its own clbit and reset.
fn arith_semantics() -> Circuit {
    let (u4, u8t) = (ClassicalType::Uint(4), ClassicalType::Uint(8));
    let mut probe = Circuit::new(1, 0);
    let a4 = probe.declare_var("a4", u4, 15).unwrap();
    let b4 = probe.declare_var("b4", u4, 1).unwrap();
    let c4 = probe.declare_var("c4", u4, 9).unwrap();
    let s8 = probe.declare_var("s8", u8t, 200).unwrap();
    let flag = probe.declare_var("flag", ClassicalType::Bool, 1).unwrap();
    let (a, b, cc, s, f) = (
        || Expr::var(a4),
        || Expr::var(b4),
        || Expr::var(c4),
        || Expr::var(s8),
        || Expr::var(flag),
    );
    let lit = Expr::uint;
    let eq = |e: Expr, v: u64| bin(Eq, e, lit(v));
    let checks: Vec<Expr> = vec![
        eq(bin(Add, a(), lit(3)), 2),
        eq(bin(Sub, b(), lit(3)), 14),
        eq(bin(Mul, cc(), lit(3)), 11),
        eq(bin(Shl, cc(), lit(1)), 2),
        eq(bin(Shr, cc(), lit(1)), 4),
        eq(bin(Shl, cc(), lit(5)), 0),
        eq(bin(Shr, cc(), lit(4)), 0),
        eq(bin(Div, cc(), lit(2)), 4),
        eq(bin(Div, a(), lit(4)), 3),
        eq(Expr::unary(UnaryOp::BitNot, cc()), 6),
        eq(bin(BitXor, a(), cc()), 6),
        eq(bin(BitAnd, a(), cc()), 9),
        eq(bin(BitOr, b(), lit(6)), 7),
        eq(Expr::cast(u4, s()), 8),
        Expr::cast(ClassicalType::Bool, cc()),
        eq(bin(Add, a(), s()), 215),
        eq(bin(Add, s(), lit(100)), 44),
        bin(Lt, cc(), s()),
        not(bin(Gt, cc(), s())),
        bin(LogicAnd, Expr::cast(ClassicalType::Bool, a()), f()),
        not(bin(
            LogicOr,
            not(f()),
            not(Expr::cast(ClassicalType::Bool, a())),
        )),
        bin(Ne, a(), cc()),
        bin(Le, cc(), lit(9)),
        not(bin(Ge, b(), lit(2))),
    ];
    let mut q = Circuit::new(1, checks.len() + 1);
    for d in probe.vars() {
        q.declare_var(d.name.clone(), d.ty, d.init).unwrap();
    }
    for (k, check) in checks.into_iter().enumerate() {
        q.push(if_expr(check, vec![x(0)])).unwrap();
        q.measure(0, k).unwrap().reset(0).unwrap();
    }
    let last = q.num_clbits() - 1;
    q.push(store(Target::Var(a4), bin(Add, a(), lit(1))))
        .unwrap();
    q.push(if_expr(eq(a(), 0), vec![x(0)])).unwrap();
    q.measure(0, last).unwrap();
    q
}

fn build(name: &str) -> Circuit {
    match name {
        "expr_conditions_bits" | "expr_conditions_bits_depolarizing" => expr_conditions_bits(),
        "store_register_expressions" => store_register_expressions(),
        "running_parity" | "running_parity_readout_depolarizing" => running_parity(),
        "counter_while" | "counter_while_damping_pauli" => counter_while(),
        "stored_decoder" | "stored_decoder_depolarizing" => stored_decoder(),
        "counted_syndrome_rounds" | "counted_syndrome_rounds_depolarizing" => {
            counted_syndrome_rounds()
        }
        "arith_semantics" => arith_semantics(),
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

/// The OpenQASM 3 text Qiskit's `qasm3.dumps` wrote for each case, read by `parse`, is
/// the circuit the Rust builder makes: it matches Aer exactly like the builder's does,
/// and gives the same counts for a seed on every backend (the parser reads
/// `c[0] && !c[1]` as a register condition where the builder writes an expression, and
/// both run the same draws).
#[test]
fn parsed_qiskit_text_matches_aer_and_the_builders() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let parsed = qcore_qasm::parse(case["qasm"].as_str().unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        check_outcome_average(name, &parsed, &case);
        let built = build(name);
        let clifford = StabilizerState::check_clifford(&built).is_ok();
        let mut backends: Vec<Box<dyn Backend>> = vec![
            Box::new(StateVectorBackend::default()),
            Box::new(MpsBackend::default()),
            Box::new(DensityMatrixBackend::default()),
        ];
        if clifford {
            backends.push(Box::new(StabilizerBackend::default()));
        }
        for backend in &backends {
            let a = run_on(backend.as_ref(), &parsed, 500, 17).unwrap();
            let b = run_on(backend.as_ref(), &built, 500, 17).unwrap();
            assert_eq!(a, b, "{name}");
        }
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
