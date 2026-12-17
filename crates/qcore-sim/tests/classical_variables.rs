//! Classical variables and expressions (M15, `docs/classical-variables.md`) on every
//! backend: analytic results, the loop and error rules, and path equivalence (a run with
//! variables is bitwise the straight-line circuit of the ops its path executed, with the
//! same draws) over thread count, fusion, blocking and remapping.
//!
//! The Aer fixture tests are in `crates/qcore-qasm/tests/aer_variables.rs`.

use num_complex::Complex64;
use qcore_ir::{
    Angle,
    BinaryOp::{self, *},
    Case, Circuit, ClassicalType, Condition, Env, Expr, Gate, Op, Target, UnaryOp, Value, Var,
};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, MpsBackend, MpsState, NoiseModel, RandomSource,
    ReadoutError, SeededRng, SimError, SimOptions, StabilizerBackend, StateVector,
    StateVectorBackend, DEFAULT_MAX_WHILE_ITERATIONS,
};

const U2: ClassicalType = ClassicalType::Uint(2);
const U3: ClassicalType = ClassicalType::Uint(3);
const U4: ClassicalType = ClassicalType::Uint(4);
const U8: ClassicalType = ClassicalType::Uint(8);
const BOOL: ClassicalType = ClassicalType::Bool;

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

fn x(target: usize) -> Op {
    gate(Gate::X, target)
}

fn bin(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::binary(op, a, b)
}

fn store(target: Target, value: Expr) -> Op {
    Op::Store { target, value }
}

fn incr(v: Var) -> Op {
    store(Target::Var(v), bin(Add, Expr::var(v), Expr::uint(1)))
}

fn if_expr(condition: Expr, then_ops: Vec<Op>, else_ops: Vec<Op>) -> Op {
    Op::IfElse {
        condition: Condition::expr(condition),
        then_ops,
        else_ops,
    }
}

fn while_expr(condition: Expr, body: Vec<Op>) -> Op {
    Op::While {
        condition: Condition::expr(condition),
        body,
    }
}

/// Every backend that runs any gate, plus the stabilizer backend when `clifford`.
fn backends(clifford: bool, noise: Option<&NoiseModel>) -> Vec<(&'static str, Box<dyn Backend>)> {
    let sv = |options| {
        let b = StateVectorBackend::default().with_options(options);
        match noise {
            Some(m) => b.with_noise(m.clone()),
            None => b,
        }
    };
    let mut out: Vec<(&'static str, Box<dyn Backend>)> = vec![
        ("statevector", Box::new(sv(SimOptions::default()))),
        ("statevector plain", Box::new(sv(SimOptions::PLAIN))),
        (
            "mps",
            Box::new(match noise {
                Some(m) => MpsBackend::default().with_noise(m.clone()),
                None => MpsBackend::default(),
            }),
        ),
        (
            "density_matrix",
            Box::new(match noise {
                Some(m) => DensityMatrixBackend::default().with_noise(m.clone()),
                None => DensityMatrixBackend::default(),
            }),
        ),
    ];
    if clifford && !noise.is_some_and(NoiseModel::has_kraus) {
        out.push((
            "stabilizer",
            Box::new(match noise {
                Some(m) => StabilizerBackend::default().with_noise(m.clone()),
                None => StabilizerBackend::default(),
            }),
        ));
    }
    out
}

/// The register every shot of `c` ends with, the same on every backend and both entry
/// points (`run_shots` and `run_shot`).
fn deterministic(c: &Circuit, clifford: bool, noise: Option<&NoiseModel>) -> Vec<bool> {
    let mut want: Option<Vec<bool>> = None;
    for (name, b) in backends(clifford, noise) {
        let mut batch = Vec::new();
        b.run_shots(c, 6, &mut SeededRng::new(11), &mut |bits| {
            batch.push(bits.to_vec())
        })
        .unwrap();
        let mut rng = SeededRng::new(12);
        batch.extend((0..6).map(|_| b.run_shot(c, &mut rng).unwrap()));
        for bits in batch {
            let want = want.get_or_insert_with(|| bits.clone());
            assert_eq!(&bits, want, "{name}");
        }
    }
    want.unwrap()
}

// ---------------------------------------------------------------- analytic

#[test]
fn a_counter_drives_a_while_loop() {
    // n counts the iterations; each flips q0; the loop runs while n < 3: q0 = 1.
    let mut c = Circuit::new(2, 3);
    let n = c.declare_var("n", U3, 0).unwrap();
    let below = bin(Lt, Expr::var(n), Expr::uint(3));
    c.push(while_expr(below, vec![x(0), incr(n)])).unwrap();
    c.measure(0, 0).unwrap();
    // Record the final count into a register to read it back: n = 3 -> clbits 1..2 = 1, 1.
    c.store(Target::Register(vec![1, 2]), Expr::cast(U2, Expr::var(n)))
        .unwrap();
    assert_eq!(deterministic(&c, true, None), [true, true, true]);
}

#[test]
fn a_loop_that_does_not_start_does_not_run() {
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U3, 5).unwrap();
    c.push(while_expr(
        bin(Lt, Expr::var(n), Expr::uint(3)),
        vec![x(0), incr(n)],
    ))
    .unwrap();
    c.measure(0, 0).unwrap();
    assert_eq!(deterministic(&c, true, None), [false]);
}

#[test]
fn a_running_parity_of_measured_bits() {
    // Three qubits prepared to fixed values, measured, parity kept in a bool; q3 = parity.
    for (bits, odd) in [
        ([1, 0, 1], false),
        ([1, 1, 1], true),
        ([0, 0, 0], false),
        ([0, 1, 0], true),
    ] {
        let mut c = Circuit::new(4, 4);
        let parity = c.declare_var("parity", BOOL, 0).unwrap();
        for (i, &b) in bits.iter().enumerate() {
            if b == 1 {
                c.x(i).unwrap();
            }
            c.measure(i, i).unwrap();
            c.store(
                Target::Var(parity),
                bin(BitXor, Expr::var(parity), Expr::clbit(i)),
            )
            .unwrap();
        }
        c.push(if_expr(Expr::var(parity), vec![x(3)], vec![]))
            .unwrap();
        c.measure(3, 3).unwrap();
        let got = deterministic(&c, true, None);
        assert_eq!(got[3], odd, "{bits:?}");
    }
}

#[test]
fn a_switch_on_an_expression_reads_the_value_after_the_preceding_store() {
    let mut c = Circuit::new(1, 2);
    let d = c.declare_var("d", U2, 0).unwrap();
    c.store(Target::Var(d), Expr::uint(2)).unwrap();
    c.switch_on(
        Value::Expr(Expr::var(d)),
        vec![
            Case::new(vec![0], vec![x(0)]),
            Case::new(vec![2], vec![gate(Gate::Z, 0), Op::Barrier]),
        ],
        vec![x(0), x(0), x(0)],
    )
    .unwrap();
    c.store(Target::Var(d), Expr::uint(1)).unwrap();
    c.switch_on(
        Value::Expr(Expr::var(d)),
        vec![Case::new(vec![1], vec![x(0)])],
        vec![],
    )
    .unwrap();
    c.measure(0, 0).unwrap();
    // The first switch takes case 2 (no flip), the second case 1 (flip).
    assert!(deterministic(&c, true, None)[0]);
}

#[test]
fn stores_into_clbits_and_registers_are_read_by_conditions() {
    let mut c = Circuit::new(1, 4);
    c.store(Target::Register(vec![0, 1, 2]), Expr::uint(5))
        .unwrap();
    c.push(if_expr(
        bin(Eq, Expr::register(vec![0, 1, 2]), Expr::uint(5)),
        vec![x(0)],
        vec![],
    ))
    .unwrap();
    c.measure(0, 3).unwrap();
    // Bits of 5 = 0b101 into clbits 0..2, then the flag.
    assert_eq!(deterministic(&c, true, None), [true, false, true, true]);
    // A narrower value zero-extends: 1 into three clbits.
    let mut c = Circuit::new(1, 3);
    c.measure(0, 2).unwrap();
    c.store(Target::Register(vec![0, 1, 2]), Expr::uint(1))
        .unwrap();
    assert_eq!(deterministic(&c, true, None), [true, false, false]);
}

#[test]
fn variables_start_from_their_initial_values_on_every_shot() {
    let mut c = Circuit::new(1, 2);
    let n = c.declare_var("n", U2, 1).unwrap();
    c.push(incr(n)).unwrap();
    c.push(if_expr(
        bin(Eq, Expr::var(n), Expr::uint(2)),
        vec![x(0)],
        vec![],
    ))
    .unwrap();
    c.measure(0, 0).unwrap();
    // 12 shots on every backend all see n = 1 first, so n = 2: a counter that carried
    // over from the previous shot would be 3, 4, ... and fail the test.
    assert_eq!(deterministic(&c, true, None), [true, false]);
}

#[test]
fn a_store_into_a_clbit_draws_no_readout_error() {
    // The measurement of q0 (in |0>) is misread as 1 always; the stored bit is not.
    let noise = NoiseModel::new().with_readout_error(ReadoutError::new(1.0, 1.0).unwrap());
    let mut c = Circuit::new(1, 3);
    c.measure(0, 0).unwrap();
    c.store(Target::Clbit(1), Expr::bool(false)).unwrap();
    c.store(Target::Clbit(2), Expr::clbit(0)).unwrap();
    for (name, b) in backends(true, Some(&noise)) {
        let mut rng = SeededRng::new(3);
        for _ in 0..4 {
            // The measurement is read as 1, the store of `false` stays 0, and the copy
            // of the misread bit is 1.
            assert_eq!(
                b.run_shot(&c, &mut rng).unwrap(),
                [true, false, true],
                "{name}"
            );
        }
    }
}

#[test]
fn a_zero_divisor_fails_the_run_on_every_backend() {
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U4, 5).unwrap();
    let zero = bin(Sub, Expr::var(n), Expr::var(n));
    // The division is behind a condition that is false: no error.
    c.push(if_expr(
        bin(Gt, Expr::var(n), Expr::uint_of(4, 9)),
        vec![store(Target::Var(n), bin(Div, Expr::var(n), zero.clone()))],
        vec![],
    ))
    .unwrap();
    c.measure(0, 0).unwrap();
    for (name, b) in backends(true, None) {
        assert!(b.run_shot(&c, &mut SeededRng::new(1)).is_ok(), "{name}");
    }
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U4, 5).unwrap();
    c.measure(0, 0).unwrap();
    c.store(Target::Var(n), bin(Div, Expr::var(n), zero_of(n)))
        .unwrap();
    for (name, b) in backends(true, None) {
        assert_eq!(
            b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
            SimError::DivisionByZero,
            "{name} run_shot"
        );
        assert_eq!(
            b.run_shots(&c, 3, &mut SeededRng::new(1), &mut |_| {})
                .unwrap_err(),
            SimError::DivisionByZero,
            "{name} run_shots"
        );
    }
    // A zero divisor in a condition fails the same way.
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U4, 5).unwrap();
    c.push(if_expr(
        bin(Eq, bin(Div, Expr::var(n), zero_of(n)), Expr::uint(1)),
        vec![],
        vec![],
    ))
    .unwrap();
    for (name, b) in backends(true, None) {
        assert_eq!(
            b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
            SimError::DivisionByZero,
            "{name} condition"
        );
    }
    assert_eq!(
        DensityMatrix::outcome_average(&c, None, SimOptions::default()).err(),
        Some(SimError::DivisionByZero)
    );
}

fn zero_of(n: Var) -> Expr {
    bin(Sub, Expr::var(n), Expr::var(n))
}

#[test]
fn a_while_under_a_variable_condition_stops_at_the_limit_or_on_break() {
    // `while (true_var)` never ends.
    let mut c = Circuit::new(1, 1);
    let go = c.declare_var("go", BOOL, 1).unwrap();
    c.push(while_expr(Expr::var(go), vec![Op::Barrier]))
        .unwrap();
    c.measure(0, 0).unwrap();
    for (name, b) in backends(true, None) {
        assert_eq!(
            b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
            SimError::LoopLimit {
                max: DEFAULT_MAX_WHILE_ITERATIONS
            },
            "{name}"
        );
    }
    let options = SimOptions {
        max_while_iterations: 10,
        ..SimOptions::default()
    };
    let b = StateVectorBackend::default().with_options(options);
    assert_eq!(
        b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
        SimError::LoopLimit { max: 10 }
    );
    // The same loop leaves through a `break` under a counter condition.
    let mut c = Circuit::new(1, 1);
    let go = c.declare_var("go", BOOL, 1).unwrap();
    let n = c.declare_var("n", U3, 0).unwrap();
    c.push(while_expr(
        Expr::var(go),
        vec![
            x(0),
            incr(n),
            if_expr(
                bin(Ge, Expr::var(n), Expr::uint(5)),
                vec![Op::Break],
                vec![],
            ),
        ],
    ))
    .unwrap();
    c.measure(0, 0).unwrap();
    // Five flips of q0 leave it at 1.
    assert_eq!(deterministic(&c, true, None), [true]);
    // `continue` skips the rest of an iteration but the counter still advances first.
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U3, 0).unwrap();
    c.push(while_expr(
        bin(Lt, Expr::var(n), Expr::uint(4)),
        vec![
            incr(n),
            if_expr(
                bin(Lt, Expr::var(n), Expr::uint(3)),
                vec![Op::Continue],
                vec![],
            ),
            x(0),
        ],
    ))
    .unwrap();
    c.measure(0, 0).unwrap();
    // n = 3 and n = 4 reach the flip: two flips, q0 = 0.
    assert_eq!(deterministic(&c, true, None), [false]);
}

#[test]
fn the_loop_limit_counts_one_entry_of_a_variable_loop() {
    // An outer `for` enters the counter loop three times; each entry runs twice.
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U3, 0).unwrap();
    c.for_loop(
        qcore_ir::LoopRange::new(0, 3),
        vec![
            store(Target::Var(n), Expr::uint_of(3, 0)),
            while_expr(bin(Lt, Expr::var(n), Expr::uint(2)), vec![x(0), incr(n)]),
        ],
    )
    .unwrap();
    c.measure(0, 0).unwrap();
    let options = SimOptions {
        max_while_iterations: 2,
        ..SimOptions::default()
    };
    let b = StateVectorBackend::default().with_options(options);
    assert_eq!(b.run_shot(&c, &mut SeededRng::new(1)).unwrap(), [false]);
}

// ---------------------------------------------------------------- path equivalence

const FORCED_PARALLEL: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: 0,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: DEFAULT_MAX_WHILE_ITERATIONS,
};

/// Fused, with and without threads, blocking and remapping (results must agree bitwise).
const EQUIVALENT: [SimOptions; 4] = [
    SimOptions {
        parallel_min_qubits: usize::MAX,
        ..FORCED_PARALLEL
    },
    FORCED_PARALLEL,
    SimOptions {
        block_qubits: 3,
        remap_min_qubits: 0,
        ..FORCED_PARALLEL
    },
    SimOptions {
        block_qubits: 3,
        ..FORCED_PARALLEL
    },
];

const NUM_CLBITS: usize = 6;
/// Clbits 0..MEASURED take measurements (each written at most once on any path); the
/// rest only take stores.
const MEASURED: usize = 4;

struct Gen {
    rng: SeededRng,
    n: usize,
    next_clbit: usize,
    clifford: bool,
    vars: Vars,
}

struct Vars {
    a: Var,
    f: Var,
    w: Var,
    i: [Var; 2],
}

impl Gen {
    fn pick(&mut self, k: usize) -> usize {
        (self.rng.next_f64() * k as f64) as usize
    }

    /// A `Uint(4)` expression.
    fn u4(&mut self, depth: usize) -> Expr {
        let kinds = if depth == 0 { 6 } else { 9 };
        match self.pick(kinds) {
            0 => Expr::var(self.vars.a),
            1 => Expr::uint_of(4, self.pick(16) as u64),
            2 => Expr::cast(U4, Expr::register(self.pair())),
            3 => Expr::cast(U4, Expr::var(self.vars.w)),
            4 => Expr::unary(UnaryOp::BitNot, Expr::var(self.vars.a)),
            5 => Expr::var(self.vars.a),
            6 => {
                let op = [Add, Sub, Mul, BitXor, BitAnd, BitOr][self.pick(6)];
                let (l, r) = (self.u4(depth - 1), self.u4(depth - 1));
                bin(op, l, r)
            }
            7 => {
                let op = [Shl, Shr][self.pick(2)];
                let l = self.u4(depth - 1);
                bin(op, l, Expr::uint_of(2, self.pick(4) as u64))
            }
            _ => {
                // The divisor is never zero: x | 1.
                let (l, r) = (self.u4(depth - 1), self.u4(depth - 1));
                bin(Div, l, bin(BitOr, r, Expr::uint_of(4, 1)))
            }
        }
    }

    fn pair(&mut self) -> Vec<usize> {
        let c0 = self.pick(NUM_CLBITS);
        vec![c0, (c0 + 1 + self.pick(NUM_CLBITS - 1)) % NUM_CLBITS]
    }

    /// A `Bool` expression.
    fn boolean(&mut self, depth: usize) -> Expr {
        let kinds = if depth == 0 { 5 } else { 7 };
        match self.pick(kinds) {
            0 => Expr::clbit(self.pick(NUM_CLBITS)),
            1 => Expr::var(self.vars.f),
            2 => {
                let op = [Lt, Le, Gt, Ge, Eq, Ne][self.pick(6)];
                let (l, r) = (self.u4(depth.saturating_sub(1)), self.u4(0));
                bin(op, l, r)
            }
            3 => Expr::cast(BOOL, self.u4(depth.saturating_sub(1))),
            4 => bin(
                Eq,
                Expr::register(self.pair()),
                Expr::uint_of(2, self.pick(4) as u64),
            ),
            5 => {
                let op = [LogicAnd, LogicOr][self.pick(2)];
                let (l, r) = (self.boolean(depth - 1), self.boolean(depth - 1));
                bin(op, l, r)
            }
            _ => Expr::unary(UnaryOp::LogicNot, self.boolean(depth - 1)),
        }
    }

    fn ops(&mut self, len: usize, depth: usize, in_loop: bool) -> Vec<Op> {
        let mut out = Vec::new();
        for _ in 0..len {
            let q = self.pick(self.n);
            let other = (q + 1 + self.pick(self.n - 1)) % self.n;
            let angle = Angle::Value(0.1 + self.pick(60) as f64 * 0.1);
            let kinds = if depth < 2 { 16 } else { 13 };
            let mut before = None;
            let op = match self.pick(kinds) {
                0 => gate(Gate::H, q),
                1 => gate(Gate::S, q),
                2 => Op::Cx {
                    control: q,
                    target: other,
                },
                3 => Op::Cz { a: q, b: other },
                4 if !self.clifford => gate(Gate::Ry(angle), q),
                5 if !self.clifford => Op::Mcp {
                    qubits: vec![q, other],
                    lambda: angle,
                },
                6 if !in_loop && self.next_clbit < MEASURED => {
                    self.next_clbit += 1;
                    Op::Measure {
                        qubit: q,
                        clbit: self.next_clbit - 1,
                    }
                }
                7 => Op::Reset { qubit: q },
                8 => store(Target::Var(self.vars.a), self.u4(2)),
                9 => store(Target::Var(self.vars.f), self.boolean(2)),
                10 => {
                    let w = self.vars.w;
                    let widened = Expr::cast(U8, self.u4(1));
                    store(Target::Var(w), bin(Add, Expr::var(w), widened))
                }
                11 => store(Target::Clbit(4), self.boolean(2)),
                12 => store(Target::Register(vec![4, 5]), Expr::cast(U2, self.u4(1))),
                13 => {
                    let (t, e) = (1 + self.pick(4), self.pick(3));
                    let condition = self.boolean(2);
                    if_expr(
                        condition,
                        self.ops(t, depth + 1, in_loop),
                        self.ops(e, depth + 1, in_loop),
                    )
                }
                14 => {
                    // `i = 0; while (i < k) { ...; i += 1 }`: a counter loop.
                    let i = self.vars.i[depth];
                    let limit = 1 + self.pick(3) as u64;
                    before = Some(store(Target::Var(i), Expr::uint_of(3, 0)));
                    let len = 1 + self.pick(3);
                    let mut body = self.ops(len, depth + 1, true);
                    body.push(incr(i));
                    while_expr(bin(Lt, Expr::var(i), Expr::uint(limit)), body)
                }
                15 => {
                    let value = Value::Expr(self.u4(1));
                    let mut cases = Vec::new();
                    for k in 0..1 + self.pick(3) {
                        let len = 1 + self.pick(2);
                        cases.push(Case::new(
                            vec![k as u64 * 5],
                            self.ops(len, depth + 1, in_loop),
                        ));
                    }
                    let len = self.pick(3);
                    let default = self.ops(len, depth + 1, in_loop);
                    Op::Switch {
                        value,
                        cases,
                        default,
                    }
                }
                // Gates a clifford run or a loop body cannot take, and measurements out
                // of clbits, fall back to X.
                _ => x(q),
            };
            out.extend(before);
            out.push(op);
        }
        out
    }
}

fn random_variable_circuit(seed: u64, clifford: bool) -> Circuit {
    let mut rng = SeededRng::new(seed);
    let n = 5 + (rng.next_f64() * 3.0) as usize;
    let mut c = Circuit::new(n, NUM_CLBITS);
    let vars = Vars {
        a: c.declare_var("a", U4, 5).unwrap(),
        f: c.declare_var("f", BOOL, 0).unwrap(),
        w: c.declare_var("w", U8, 200).unwrap(),
        i: [
            c.declare_var("i0", U3, 0).unwrap(),
            c.declare_var("i1", U3, 0).unwrap(),
        ],
    };
    let mut g = Gen {
        rng,
        n,
        next_clbit: 0,
        clifford,
        vars,
    };
    let len = 12 + g.pick(24);
    for op in g.ops(len, 0, false) {
        c.push(op).unwrap();
    }
    c
}

/// The straight-line circuit of the path a run took: the ops it executed, with every
/// classical op (store, condition, loop, switch) replayed by the evaluator and dropped.
/// `bits` is the run's final register; a measured clbit is written at most once, and a
/// clbit that is stored into is never measured, so each read sees what the run saw.
fn path(c: &Circuit, bits: &[bool]) -> Circuit {
    struct State<'a> {
        register: Vec<bool>,
        values: Vec<u64>,
        circuit: &'a Circuit,
        bits: &'a [bool],
    }
    fn walk(ops: &[Op], s: &mut State<'_>, out: &mut Circuit) {
        for op in ops {
            match op {
                Op::IfElse {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    let env = Env {
                        register: &s.register,
                        decls: s.circuit.vars(),
                        values: &s.values,
                    };
                    let body = if condition.eval(&env).unwrap() {
                        then_ops
                    } else {
                        else_ops
                    };
                    walk(body, s, out);
                }
                Op::While { condition, body } => loop {
                    let env = Env {
                        register: &s.register,
                        decls: s.circuit.vars(),
                        values: &s.values,
                    };
                    if !condition.eval(&env).unwrap() {
                        break;
                    }
                    walk(body, s, out);
                },
                Op::Switch {
                    value,
                    cases,
                    default,
                } => {
                    let env = Env {
                        register: &s.register,
                        decls: s.circuit.vars(),
                        values: &s.values,
                    };
                    let v = value.eval(&env).unwrap();
                    let body = cases
                        .iter()
                        .find(|c| c.values.contains(&v))
                        .map_or(default, |c| &c.body);
                    walk(body, s, out);
                }
                Op::Store { target, value } => {
                    let env = Env {
                        register: &s.register,
                        decls: s.circuit.vars(),
                        values: &s.values,
                    };
                    let v = value.eval(&env).unwrap();
                    match target {
                        Target::Var(var) => s.values[var.0 as usize] = v,
                        Target::Clbit(b) => s.register[*b] = v != 0,
                        Target::Register(bs) => {
                            for (k, &b) in bs.iter().enumerate() {
                                s.register[b] = v >> k & 1 == 1;
                            }
                        }
                        Target::Index(var, index) => {
                            let k = index.eval(&env).unwrap();
                            let slot = &mut s.values[var.0 as usize];
                            *slot = (*slot & !(1 << k)) | (u64::from(v != 0) << k);
                        }
                    }
                }
                Op::Measure { clbit, .. } => {
                    s.register[*clbit] = s.bits[*clbit];
                    out.push(op.clone()).unwrap();
                }
                _ => {
                    out.push(op.clone()).unwrap();
                }
            }
        }
    }
    let mut out = Circuit::new(c.num_qubits(), c.num_clbits());
    let mut state = State {
        register: vec![false; c.num_clbits()],
        values: c.vars().iter().map(|d| d.init).collect(),
        circuit: c,
        bits,
    };
    walk(c.ops(), &mut state, &mut out);
    out
}

#[test]
fn a_run_with_variables_is_its_path_run_as_a_plain_circuit() {
    let mut paths_seen = std::collections::HashSet::new();
    let mut with_loops = 0;
    for seed in 0..120 {
        let c = random_variable_circuit(seed, false);
        with_loops += usize::from(c.has_loops());
        for options in EQUIVALENT
            .into_iter()
            .chain([SimOptions::PLAIN, SimOptions::default()])
        {
            let mut sv = StateVector::zero_with(c.num_qubits(), options).unwrap();
            let bits = sv.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
            let straight = path(&c, &bits);
            assert!(!straight.has_conditions());
            paths_seen.insert(format!("{seed}:{bits:?}"));
            let mut want = StateVector::zero_with(c.num_qubits(), options).unwrap();
            let want_bits = want
                .run_circuit(&straight, &mut SeededRng::new(seed))
                .unwrap();
            // Stores write the stored clbits after the run's own measurements; compare
            // the measured ones, which the straight-line circuit also writes.
            assert_eq!(bits[..MEASURED], want_bits[..MEASURED], "seed {seed}");
            assert_eq!(
                sv.amplitudes(),
                want.amplitudes(),
                "seed {seed}, {options:?}"
            );
        }
        let mut dm = DensityMatrix::zero(c.num_qubits()).unwrap();
        let bits = dm.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
        let mut want = DensityMatrix::zero(c.num_qubits()).unwrap();
        let want_bits = want
            .run_circuit(&path(&c, &bits), &mut SeededRng::new(seed))
            .unwrap();
        assert_eq!(bits[..MEASURED], want_bits[..MEASURED]);
        assert_eq!(dm.matrix(), want.matrix(), "seed {seed}");
        let mut mps = MpsState::zero(c.num_qubits());
        let bits = mps.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
        let mut want = MpsState::zero(c.num_qubits());
        let want_bits = want
            .run_circuit(&path(&c, &bits), &mut SeededRng::new(seed))
            .unwrap();
        assert_eq!(bits[..MEASURED], want_bits[..MEASURED]);
        assert_eq!(
            mps.amplitudes().unwrap(),
            want.amplitudes().unwrap(),
            "seed {seed}"
        );
    }
    assert!(paths_seen.len() > 100);
    assert!(with_loops > 20, "{with_loops} circuits with a counter loop");
}

#[test]
fn stabilizer_runs_with_variables_follow_their_paths() {
    for seed in 0..120 {
        let c = random_variable_circuit(seed, true);
        let b = StabilizerBackend::default();
        let bits = b.run_shot(&c, &mut SeededRng::new(seed)).unwrap();
        let want = b
            .run_shot(&path(&c, &bits), &mut SeededRng::new(seed))
            .unwrap();
        assert_eq!(bits[..MEASURED], want[..MEASURED], "seed {seed}");
    }
}

#[test]
fn stabilizer_and_state_vector_agree_on_variable_circuits() {
    // The same circuit, 5σ on every register bit's frequency.
    let shots = 4_000;
    for seed in 0..20 {
        let c = random_variable_circuit(seed, true);
        let mut freq = Vec::new();
        for b in [
            Box::new(StabilizerBackend::default()) as Box<dyn Backend>,
            Box::new(StateVectorBackend::default()),
        ] {
            let mut counts = vec![0usize; NUM_CLBITS];
            b.run_shots(&c, shots, &mut SeededRng::new(100 + seed), &mut |bits| {
                for (k, &v) in bits.iter().enumerate() {
                    counts[k] += usize::from(v);
                }
            })
            .unwrap();
            freq.push(counts);
        }
        for k in 0..NUM_CLBITS {
            let (a, b) = (freq[0][k] as f64, freq[1][k] as f64);
            let p = (a + b) / (2.0 * shots as f64);
            let sigma = (2.0 * p * (1.0 - p) * shots as f64).sqrt();
            assert!(
                (a - b).abs() <= 5.0 * sigma + 2.0,
                "seed {seed}, clbit {k}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn runs_with_variables_do_not_depend_on_threads_blocking_or_remapping() {
    for seed in 0..120 {
        let c = random_variable_circuit(seed, false);
        let runs: Vec<(Vec<bool>, Vec<Complex64>)> = EQUIVALENT
            .into_iter()
            .map(|options| {
                let mut sv = StateVector::zero_with(c.num_qubits(), options).unwrap();
                let bits = sv.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
                (bits, sv.amplitudes().to_vec())
            })
            .collect();
        for r in &runs[1..] {
            assert_eq!(r, &runs[0], "seed {seed}");
        }
        let shots = |options: SimOptions| {
            let mut out = Vec::new();
            StateVectorBackend::default()
                .with_options(options)
                .run_shots(&c, 64, &mut SeededRng::new(seed), &mut |b| {
                    out.push(b.to_vec())
                })
                .unwrap();
            out
        };
        let first = shots(EQUIVALENT[0]);
        for options in &EQUIVALENT[1..] {
            assert_eq!(shots(*options), first, "seed {seed}");
        }
    }
}

#[test]
fn the_outcome_average_with_variables_matches_the_weighted_paths() {
    // The averaged state is the probability-weighted sum over the final registers of the
    // per-register states; its trace is 1 and its registers' probabilities sum to 1.
    for seed in 0..12 {
        let c = random_variable_circuit(seed, false);
        if c.has_loops() {
            continue;
        }
        let mut avg = DensityMatrix::outcome_average(&c, None, SimOptions::default()).unwrap();
        let total: f64 = avg.registers.iter().map(|(_, p)| p).sum();
        assert!((total + avg.dropped - 1.0).abs() < 1e-10, "seed {seed}");
        let trace: f64 = (0..1usize << c.num_qubits())
            .map(|i| avg.rho.matrix()[i * (1 << c.num_qubits()) + i].re)
            .sum();
        assert!((trace - 1.0).abs() < 1e-10, "seed {seed}");
        // Sampling agrees with the exact register probabilities within 5σ.
        let shots = 4_000;
        let mut counts = std::collections::HashMap::<Vec<bool>, usize>::new();
        StateVectorBackend::default()
            .run_shots(&c, shots, &mut SeededRng::new(seed), &mut |bits| {
                *counts.entry(bits.to_vec()).or_default() += 1
            })
            .unwrap();
        for (bits, p) in &avg.registers {
            let got = counts.get(bits).copied().unwrap_or(0) as f64 / shots as f64;
            let sigma = (p * (1.0 - p) / shots as f64).sqrt();
            assert!(
                (got - p).abs() <= 5.0 * sigma + 1e-3,
                "seed {seed}: {bits:?}"
            );
        }
    }
}
