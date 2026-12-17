//! Classical state shared across `Session` calls (M16, `docs/session-state.md`): a
//! circuit split across calls against the whole circuit in one call (D5), noise
//! statistics, failed calls, readout errors on carried clbits, and the paths that
//! must not change.

use qcore_ir::{
    BinaryOp::*, Case, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target, Value, Var,
};
use qcore_rt::Session;
use qcore_sim::{KrausChannel, MpsOptions, NoiseModel, PauliChannel, ReadoutError, SimOptions};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    StateVector,
    DensityMatrix,
    Mps,
    Stabilizer,
}

const ALL: [Kind; 4] = [
    Kind::StateVector,
    Kind::DensityMatrix,
    Kind::Mps,
    Kind::Stabilizer,
];

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

fn increment(var: Var) -> Op {
    Op::Store {
        target: Target::Var(var),
        value: Expr::binary(Add, Expr::var(var), Expr::uint(1)),
    }
}

/// Teleports `q0` (prepared by `h; s`, or `h; ry(0.7)` when not Clifford) to `q2`,
/// correcting with conditions on the two measured clbits; with `measure_out`, then
/// measures `q2` in the X basis into clbit 2.
fn teleport(clifford: bool, measure_out: bool) -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.h(0).unwrap();
    if clifford {
        c.s(0).unwrap();
    } else {
        c.ry(0.7, 0).unwrap();
    }
    c.h(1)
        .unwrap()
        .cx(1, 2)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .h(0)
        .unwrap();
    c.measure(0, 0).unwrap().measure(1, 1).unwrap();
    c.if_else(Condition::bit(1, true), vec![gate(Gate::X, 2)], vec![])
        .unwrap();
    c.if_else(Condition::bit(0, true), vec![gate(Gate::Z, 2)], vec![])
        .unwrap();
    if measure_out {
        c.h(2).unwrap().measure(2, 2).unwrap();
    }
    c
}

/// Repeat until success as a `while`: measure `h|0⟩` until it gives 1, counting the
/// retries in `tries`, then entangle a second qubit.
fn repeat_until_success() -> Circuit {
    let mut c = Circuit::new(2, 1);
    let tries = c.declare_var("tries", ClassicalType::Uint(8), 0).unwrap();
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.while_loop(
        Condition::bit(0, false),
        vec![
            gate(Gate::H, 0),
            Op::Measure { qubit: 0, clbit: 0 },
            increment(tries),
        ],
    )
    .unwrap();
    c.cx(0, 1).unwrap().h(1).unwrap();
    c
}

/// A three-qubit bit-flip code with a random error on data qubit 1 (controlled by
/// `q5` in |+⟩): the syndrome is measured, stored as the decision `fix` and decoded
/// by a switch on it; the ancillas are reset.
fn syndrome_decoder() -> Circuit {
    let mut c = Circuit::new(6, 2);
    let fix = c.declare_var("fix", ClassicalType::Uint(2), 0).unwrap();
    c.h(0).unwrap().cx(0, 1).unwrap().cx(0, 2).unwrap();
    c.h(5).unwrap().cx(5, 1).unwrap();
    c.cx(0, 3)
        .unwrap()
        .cx(1, 3)
        .unwrap()
        .cx(1, 4)
        .unwrap()
        .cx(2, 4)
        .unwrap();
    c.measure(3, 0).unwrap().measure(4, 1).unwrap();
    c.store(Target::Var(fix), Expr::register(vec![0, 1]))
        .unwrap();
    c.switch_on(
        Value::Expr(Expr::var(fix)),
        vec![
            Case::new(vec![1], vec![gate(Gate::X, 0)]),
            Case::new(vec![3], vec![gate(Gate::X, 1)]),
            Case::new(vec![2], vec![gate(Gate::X, 2)]),
        ],
        vec![],
    )
    .unwrap();
    c.reset(3).unwrap().reset(4).unwrap();
    c
}

/// A loop driven by a counter `n` that later ops read again: a variable that
/// restarted at its initial value in a later call would run the last loop five times
/// instead of twice.
fn counter_loop() -> Circuit {
    let mut c = Circuit::new(2, 1);
    let n = c.declare_var("n", ClassicalType::Uint(3), 0).unwrap();
    let below = |k: u64| Condition::expr(Expr::binary(Lt, Expr::var(n), Expr::uint(k)));
    c.h(0).unwrap();
    c.while_loop(
        below(3),
        vec![
            gate(Gate::H, 1),
            Op::Cx {
                control: 0,
                target: 1,
            },
            increment(n),
        ],
    )
    .unwrap();
    c.measure(1, 0).unwrap();
    c.if_else(Condition::bit(0, true), vec![gate(Gate::X, 0)], vec![])
        .unwrap();
    c.while_loop(below(5), vec![gate(Gate::X, 1), increment(n)])
        .unwrap();
    c
}

/// M21 (`docs/classical-extensions.md`): a float counter that grows by 0.75 from 0.5
/// (two loop rounds), a measured bit kept in one bit of a uint through `Index`, and a
/// float negated at the end; Clifford, so every engine runs it.
fn float_index_loop() -> Circuit {
    let mut c = Circuit::new(2, 2);
    let x = c.declare_float_var("x", 0.5).unwrap();
    let u = c.declare_var("u", ClassicalType::Uint(2), 0).unwrap();
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.push(Op::Store {
        target: Target::Index(u, Expr::uint(1)),
        value: Expr::clbit(0),
    })
    .unwrap();
    c.while_loop(
        Condition::expr(Expr::binary(Lt, Expr::var(x), Expr::float(2.0))),
        vec![
            gate(Gate::H, 1),
            Op::Cx {
                control: 0,
                target: 1,
            },
            Op::Store {
                target: Target::Var(x),
                value: Expr::binary(Add, Expr::var(x), Expr::float(0.75)),
            },
        ],
    )
    .unwrap();
    c.measure(1, 1).unwrap();
    c.push(Op::IfElse {
        condition: Condition::expr(Expr::binary(
            LogicAnd,
            Expr::index(Expr::var(u), Expr::uint(1)),
            Expr::clbit(1),
        )),
        then_ops: vec![gate(Gate::X, 0)],
        else_ops: vec![],
    })
    .unwrap();
    c.push(Op::Store {
        target: Target::Var(x),
        value: Expr::unary(qcore_ir::UnaryOp::Negate, Expr::var(x)),
    })
    .unwrap();
    c
}

/// The test circuits, each with whether it is Clifford.
fn circuits() -> Vec<(&'static str, Circuit, bool)> {
    vec![
        ("teleport", teleport(false, false), false),
        ("teleport (Clifford)", teleport(true, false), true),
        ("repeat until success", repeat_until_success(), true),
        ("syndrome decoder", syndrome_decoder(), true),
        ("counter loop", counter_loop(), true),
        ("float and index", float_index_loop(), true),
    ]
}

fn kinds(clifford: bool) -> impl Iterator<Item = Kind> {
    ALL.into_iter()
        .filter(move |&k| clifford || k != Kind::Stabilizer)
}

fn session(kind: Kind, n: usize, seed: u64, fuse: bool, noise: Option<NoiseModel>) -> Session {
    let options = if fuse {
        SimOptions::default()
    } else {
        SimOptions::PLAIN
    };
    match kind {
        Kind::StateVector => match noise {
            Some(noise) => Session::with_noise(n, seed, options, noise),
            None => Session::with_options(n, seed, options),
        },
        Kind::DensityMatrix => Session::with_density_matrix(n, seed, options, noise),
        Kind::Mps => Session::with_mps(
            n,
            seed,
            MpsOptions {
                fuse,
                ..Default::default()
            },
            noise,
        ),
        Kind::Stabilizer => Session::with_stabilizer(n, seed, noise),
    }
    .unwrap()
}

/// Runs `whole` on `s` (after sharing its classical state) as one call per stretch
/// between the top-level op indices `cuts`; every call's return value is its clbits
/// after the call.
fn run_parts(mut s: Session, whole: &Circuit, cuts: &[usize]) -> Session {
    s.share_classical_of(whole).unwrap();
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(whole.ops().len());
    for w in bounds.windows(2) {
        let mut part = s.circuit();
        for op in &whole.ops()[w[0]..w[1]] {
            part.push(op.clone()).unwrap();
        }
        let got = s.apply(&part).unwrap();
        assert_eq!(got, s.register()[..part.num_clbits()]);
    }
    s
}

/// Every split into two calls at a top-level op boundary, and one call per op.
fn splits(whole: &Circuit) -> Vec<Vec<usize>> {
    let len = whole.ops().len();
    let mut out: Vec<Vec<usize>> = (1..len).map(|k| vec![k]).collect();
    out.push((1..len).collect());
    out
}

/// What a run leaves behind: the shared register and values, the state's bits (the
/// density matrix, or the amplitudes) and the generator's next draws.
#[derive(Debug, PartialEq)]
struct Snapshot {
    register: Vec<bool>,
    values: Vec<u64>,
    state: Vec<(u64, u64)>,
    next_draws: Vec<usize>,
}

fn values(s: &Session, whole: &Circuit) -> Vec<u64> {
    (0..whole.vars().len())
        .map(|i| s.value(Var(i as u32)).unwrap())
        .collect()
}

fn state(s: &mut Session, kind: Kind) -> Vec<(f64, f64)> {
    let amps = match kind {
        Kind::DensityMatrix => s.density_matrix().unwrap(),
        _ => s.amplitudes().unwrap(),
    };
    amps.iter().map(|a| (a.re, a.im)).collect()
}

fn snapshot(mut s: Session, kind: Kind, whole: &Circuit) -> Snapshot {
    Snapshot {
        register: s.register().to_vec(),
        values: values(&s, whole),
        state: state(&mut s, kind)
            .into_iter()
            .map(|(re, im)| (re.to_bits(), im.to_bits()))
            .collect(),
        next_draws: s.sample(8).unwrap(),
    }
}

/// D5: noiseless with fusion off, a split run applies the same kernels and takes the
/// same draws in the same order as the whole circuit in one call, on every engine.
#[test]
fn split_runs_match_the_whole_circuit_bitwise_without_fusion() {
    for (name, whole, clifford) in circuits() {
        let n = whole.num_qubits();
        for kind in kinds(clifford) {
            for seed in 0..8 {
                let fresh = || session(kind, n, seed, false, None);
                let want = snapshot(run_parts(fresh(), &whole, &[]), kind, &whole);
                for cuts in splits(&whole) {
                    let got = snapshot(run_parts(fresh(), &whole, &cuts), kind, &whole);
                    assert_eq!(got, want, "{name} on {kind:?}, seed {seed}, cuts {cuts:?}");
                }
            }
        }
    }
}

/// D5: with fusion on, the blocks are grouped differently across call boundaries:
/// the final state agrees within 1e-12 and the outcomes and variables are equal.
#[test]
fn split_runs_match_the_whole_circuit_within_rounding_with_fusion() {
    for (name, whole, _) in circuits() {
        let n = whole.num_qubits();
        for kind in [Kind::StateVector, Kind::DensityMatrix, Kind::Mps] {
            for seed in 0..8 {
                let fresh = || session(kind, n, seed, true, None);
                let mut want = run_parts(fresh(), &whole, &[]);
                let want_state = state(&mut want, kind);
                for cuts in splits(&whole) {
                    let mut got = run_parts(fresh(), &whole, &cuts);
                    let at = format!("{name} on {kind:?}, seed {seed}, cuts {cuts:?}");
                    assert_eq!(got.register(), want.register(), "{at}");
                    assert_eq!(values(&got, &whole), values(&want, &whole), "{at}");
                    for (a, b) in state(&mut got, kind).iter().zip(&want_state) {
                        let d = (a.0 - b.0).hypot(a.1 - b.1);
                        assert!(d < 1e-12, "{at}: deviation {d}");
                    }
                }
            }
        }
    }
}

fn gate_errors(kraus: bool) -> NoiseModel {
    let one = ["h", "x", "z", "s", "ry"];
    let mut m = NoiseModel::new()
        .with_gate_error(PauliChannel::depolarizing(1, 0.04).unwrap(), &one, None)
        .unwrap()
        .with_gate_error(PauliChannel::depolarizing(2, 0.06).unwrap(), &["cx"], None)
        .unwrap()
        .with_gate_error(PauliChannel::bit_flip(0.03).unwrap(), &["measure"], None)
        .unwrap();
    if kraus {
        m = m
            .with_gate_error(KrausChannel::amplitude_damping(0.05).unwrap(), &one, None)
            .unwrap();
    }
    m
}

fn with_readout(m: NoiseModel) -> NoiseModel {
    m.with_readout_error(ReadoutError::new(0.04, 0.07).unwrap())
}

/// D5: under noise, gate errors are pre-sampled per call and readout errors are drawn
/// where each call's own rule puts them, so a split run takes the same draws in
/// another order. Over many seeds the outcome distributions agree within 5σ.
#[test]
fn noisy_split_runs_match_the_whole_circuit_in_distribution() {
    const SEEDS: u64 = 1500;
    let noisy = [
        ("teleport", teleport(false, true), false),
        ("teleport (Clifford)", teleport(true, true), true),
        ("syndrome decoder", syndrome_decoder(), true),
        ("counter loop", counter_loop(), true),
        ("float and index", float_index_loop(), true),
    ];
    for (name, whole, clifford) in noisy {
        let n = whole.num_qubits();
        let one_per_op: Vec<usize> = (1..whole.ops().len()).collect();
        for kind in kinds(clifford) {
            // The stabilizer engine takes no Kraus channels.
            let model = with_readout(gate_errors(kind != Kind::Stabilizer));
            let mut counts = [
                vec![0u64; 1 << whole.num_clbits()],
                vec![0u64; 1 << whole.num_clbits()],
            ];
            for seed in 0..SEEDS {
                for (side, cuts) in [&[][..], &one_per_op[..]].into_iter().enumerate() {
                    let s = run_parts(
                        session(kind, n, seed, true, Some(model.clone())),
                        &whole,
                        cuts,
                    );
                    let index: usize = s
                        .register()
                        .iter()
                        .enumerate()
                        .map(|(i, &b)| usize::from(b) << i)
                        .sum();
                    counts[side][index] += 1;
                }
            }
            for (outcome, (&a, &b)) in counts[0].iter().zip(&counts[1]).enumerate() {
                let total = 2.0 * SEEDS as f64;
                let p = (a + b) as f64 / total;
                let sigma = (2.0 * p * (1.0 - p) / SEEDS as f64).sqrt();
                let diff = (a as f64 - b as f64).abs() / SEEDS as f64;
                assert!(
                    diff <= 5.0 * sigma + 1.0 / SEEDS as f64,
                    "{name} on {kind:?}, outcome {outcome}: whole {a}, split {b}"
                );
            }
        }
    }
}

/// D5: on the density matrix, gate errors are channels and take no draw, so with gate
/// noise only and fusion off a split run stays bitwise equal to the whole circuit.
#[test]
fn density_matrix_split_runs_with_gate_noise_only_stay_bitwise() {
    for (name, whole, _) in circuits() {
        let n = whole.num_qubits();
        for seed in 0..4 {
            let fresh = || session(Kind::DensityMatrix, n, seed, false, Some(gate_errors(true)));
            let kind = Kind::DensityMatrix;
            let want = snapshot(run_parts(fresh(), &whole, &[]), kind, &whole);
            for cuts in splits(&whole) {
                let got = snapshot(run_parts(fresh(), &whole, &cuts), kind, &whole);
                assert_eq!(got, want, "{name}, seed {seed}, cuts {cuts:?}");
            }
        }
    }
}

/// D3: a clbit the call does not measure keeps its carried value; the call's own
/// clbits start at the carried bits (a condition reads them) and the return value is
/// the call's clbits after the call.
#[test]
fn carried_clbits_feed_conditions_and_survive_calls_that_do_not_measure_them() {
    // `if c1 { x q0 }; measure q0 -> c0`, on a three-bit shared register.
    let mut c = Circuit::new(1, 2);
    c.if_else(Condition::bit(1, true), vec![gate(Gate::X, 0)], vec![])
        .unwrap();
    c.measure(0, 0).unwrap();
    let mut plain = Circuit::new(1, 3);
    plain.measure(0, 0).unwrap();
    for kind in ALL {
        let mut s = session(kind, 1, 3, true, None);
        s.share_classical(3, &[]).unwrap();
        s.set_register(&[false, true, true]).unwrap();
        assert_eq!(s.apply(&c).unwrap(), [true, true], "{kind:?}");
        assert_eq!(s.register(), [true, true, true], "{kind:?}");
        // A circuit without conditions measures clbit 0 only: 1 and 2 keep their bits.
        assert_eq!(s.apply(&plain).unwrap(), [true, true, true], "{kind:?}");
        s.set_register(&[true, true, false]).unwrap();
        s.reset(0).unwrap();
        assert_eq!(s.apply(&plain).unwrap(), [false, true, false], "{kind:?}");
    }
}

/// D3: readout errors follow the call's own rule and never touch a carried clbit the
/// call does not measure, with and without conditions.
#[test]
fn readout_errors_never_flip_carried_clbits_the_call_does_not_measure() {
    let always = NoiseModel::new().with_readout_error(ReadoutError::new(1.0, 1.0).unwrap());
    let mut terminal = Circuit::new(1, 3);
    terminal.measure(0, 0).unwrap();
    // The same measurement in a circuit with a condition: drawn right after it.
    let mut conditional = terminal.clone();
    conditional
        .if_else(Condition::bit(2, true), vec![], vec![])
        .unwrap();
    for kind in ALL {
        for c in [&terminal, &conditional] {
            let mut s = session(kind, 1, 5, true, Some(always.clone()));
            s.share_classical(3, &[]).unwrap();
            s.set_register(&[false, true, false]).unwrap();
            // |0⟩ is always read as 1; clbits 1 and 2 are not measured.
            assert_eq!(s.apply(c).unwrap(), [true, true, false], "{kind:?}");
            assert_eq!(s.register(), [true, true, false], "{kind:?}");
        }
    }
}

/// D3: a call that fails leaves the shared register and variables as they were, on
/// every engine, whether it fails before the run or half-way through it.
#[test]
fn a_failed_call_leaves_the_shared_state_as_it_was() {
    let mut template = Circuit::new(2, 2);
    let v = template
        .declare_var("v", ClassicalType::Uint(2), 0)
        .unwrap();
    let z = template
        .declare_var("z", ClassicalType::Uint(2), 0)
        .unwrap();
    // Measures and stores, then divides by `z = 0`.
    let mut divide = template.clone();
    divide.x(0).unwrap().measure(0, 0).unwrap();
    divide.store(Target::Var(v), Expr::uint(1)).unwrap();
    divide.store(Target::Clbit(1), Expr::bool(false)).unwrap();
    divide
        .store(
            Target::Var(v),
            Expr::binary(Div, Expr::uint(1), Expr::var(z)),
        )
        .unwrap();
    // Measures and stores, then loops forever.
    let mut forever = template.clone();
    forever.x(0).unwrap().measure(0, 0).unwrap();
    forever.store(Target::Var(v), Expr::uint(2)).unwrap();
    forever.while_loop(Condition::bit(0, true), vec![]).unwrap();
    for kind in ALL {
        for (c, error) in [
            (&divide, qcore_sim::SimError::DivisionByZero),
            (
                &forever,
                qcore_sim::SimError::LoopLimit {
                    max: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
                },
            ),
        ] {
            let mut s = session(kind, 2, 7, true, None);
            s.share_classical_of(&template).unwrap();
            s.set_register(&[false, true]).unwrap();
            s.set_value(v, 3).unwrap();
            assert_eq!(s.apply(c), Err(error.clone()), "{kind:?}");
            assert_eq!(s.register(), [false, true], "{kind:?} after {error:?}");
            assert_eq!(s.value(v).unwrap(), 3, "{kind:?} after {error:?}");
            assert_eq!(s.value(z).unwrap(), 0, "{kind:?} after {error:?}");
        }
    }
}

/// What a mid-run `LoopLimit` or `DivisionByZero` leaves in the quantum state (D3:
/// checked and documented in `Session`'s documentation, not changed in M16): the ops
/// run before the error stay applied on every engine, except an MPS session with
/// `fail_on_truncation`, which restores its snapshot; with fusion, a fused gate still
/// waiting when the error is found is dropped.
#[test]
fn mid_run_errors_keep_the_ops_already_run() {
    // `x q0; measure q0 -> c0; x q1; v = 1 / z` (z = 0): q0 is flushed by the
    // measurement, the lone `x q1` may still wait in the fuser.
    let mut divide = Circuit::new(2, 1);
    let v = divide.declare_var("v", ClassicalType::Uint(2), 0).unwrap();
    let z = divide.declare_var("z", ClassicalType::Uint(2), 0).unwrap();
    divide.x(0).unwrap().measure(0, 0).unwrap().x(1).unwrap();
    divide
        .store(
            Target::Var(v),
            Expr::binary(Div, Expr::uint(1), Expr::var(z)),
        )
        .unwrap();
    let mut forever = Circuit::new(2, 1);
    forever.x(0).unwrap().measure(0, 0).unwrap().x(1).unwrap();
    forever.while_loop(Condition::bit(0, true), vec![]).unwrap();
    // (engine, fusion, fail_on_truncation) -> (P(q0 = 1), P(q1 = 1)) after the error.
    let cases = [
        (Kind::StateVector, false, false, (1.0, 1.0)),
        (Kind::StateVector, true, false, (1.0, 0.0)),
        (Kind::DensityMatrix, false, false, (1.0, 1.0)),
        (Kind::DensityMatrix, true, false, (1.0, 0.0)),
        (Kind::Stabilizer, false, false, (1.0, 1.0)),
        (Kind::Mps, false, false, (1.0, 1.0)),
        (Kind::Mps, true, false, (1.0, 0.0)),
        (Kind::Mps, true, true, (0.0, 0.0)),
    ];
    for (kind, fuse, fail_on_truncation, want) in cases {
        for c in [&divide, &forever] {
            for shared in [false, true] {
                let mut s = match kind {
                    Kind::Mps => Session::with_mps(
                        2,
                        11,
                        MpsOptions {
                            fuse,
                            fail_on_truncation,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap(),
                    _ => session(kind, 2, 11, fuse, None),
                };
                if shared {
                    s.share_classical_of(c).unwrap();
                }
                assert!(s.apply(c).is_err());
                let got = (s.probability(0).unwrap(), s.probability(1).unwrap());
                assert_eq!(
                    got, want,
                    "{kind:?}, fuse {fuse}, fail_on_truncation {fail_on_truncation}, shared {shared}"
                );
            }
        }
    }
}

/// #231: with cache blocking, a mid-run error applies the kernels still waiting in the
/// blocked run before the call returns, so a state-vector session holds what it holds
/// without blocking and the next call does not apply them later. (A density matrix
/// flushes that run before every read, so a session cannot see the difference there;
/// `kernel_equivalence.rs` checks both engines.)
#[test]
fn mid_run_errors_do_not_depend_on_the_block_size() {
    // `x q0; v = 1 / z` (z = 0) on 8 qubits: with blocks of 4 qubits, `x q0` waits in
    // the blocked run when the division fails.
    let mut divide = Circuit::new(8, 0);
    let v = divide.declare_var("v", ClassicalType::Uint(2), 0).unwrap();
    let z = divide.declare_var("z", ClassicalType::Uint(2), 0).unwrap();
    divide.x(0).unwrap();
    divide
        .store(
            Target::Var(v),
            Expr::binary(Div, Expr::uint(1), Expr::var(z)),
        )
        .unwrap();
    let mut flip = Circuit::new(8, 0);
    flip.x(7).unwrap();
    for block_qubits in [0, 4] {
        let options = SimOptions {
            block_qubits,
            ..SimOptions::PLAIN
        };
        let mut s = Session::with_options(8, 3, options).unwrap();
        assert_eq!(s.apply(&divide), Err(qcore_sim::SimError::DivisionByZero));
        assert_eq!(
            s.probability(0).unwrap(),
            1.0,
            "block_qubits {block_qubits}"
        );
        s.apply(&flip).unwrap();
        let got = (s.probability(0).unwrap(), s.probability(7).unwrap());
        assert_eq!(got, (1.0, 1.0), "block_qubits {block_qubits}");
    }
}

/// D6 and open point 5: without shared state every call starts from a zero register
/// and the initial values, as in v0.12.0; with shared state, `measure` and `reset`
/// still touch no register, noiseless or noisy, and a queued unitary call returns
/// the shared clbits as they are.
#[test]
fn sessions_without_shared_state_and_qubit_calls_are_unchanged() {
    let mut set = Circuit::new(2, 2);
    set.x(0).unwrap().measure(0, 0).unwrap();
    let mut read = Circuit::new(2, 2);
    read.if_else(Condition::bit(0, true), vec![gate(Gate::X, 1)], vec![])
        .unwrap();
    read.measure(1, 1).unwrap();
    let mut unitary = Circuit::new(2, 2);
    unitary.h(1).unwrap();
    let readout = NoiseModel::new().with_readout_error(ReadoutError::new(1.0, 1.0).unwrap());
    for kind in ALL {
        let mut s = session(kind, 2, 13, true, None);
        assert_eq!(s.apply(&set).unwrap(), [true, false], "{kind:?}");
        // A fresh register: c0 reads false, so q1 is not flipped.
        assert_eq!(s.apply(&read).unwrap(), [false, false], "{kind:?}");
        assert!(s.register().is_empty());

        for noise in [None, Some(readout.clone())] {
            let mut s = session(kind, 2, 13, true, noise);
            s.share_classical(2, &[]).unwrap();
            s.set_register(&[true, false]).unwrap();
            s.measure(0).unwrap();
            s.reset(0).unwrap();
            assert_eq!(s.register(), [true, false], "{kind:?}");
            assert_eq!(s.apply(&unitary).unwrap(), [true, false], "{kind:?}");
        }
    }
}

/// A state-vector session whose noise is sampled during the run (a Kraus channel in
/// the model, or gate errors and a loop in the circuit) queues the ops between noisy
/// points and register reads, and runs that queue before each Kraus channel and before
/// every read of the register. A mid-run error is found at such a read, so the queue
/// has run and the state keeps it, with fusion on or off, also when the read is a
/// `while` check reached straight from the end of a nested block (`tail`, which
/// dropped `x q1` before #235).
#[test]
fn mid_run_errors_keep_the_trajectory_queue() {
    // An amplitude-damping channel on `h`, which neither circuit uses: the model
    // samples during the run, and no channel changes the state.
    let kraus = || {
        NoiseModel::new()
            .with_gate_error(KrausChannel::amplitude_damping(0.05).unwrap(), &["h"], None)
            .unwrap()
    };
    // `x q0; measure q0 -> c0; x q1; v = 1 / z` (z = 0): the store reads the
    // register, so the queue (`x q1` included) runs before the division fails.
    let mut divide = Circuit::new(2, 1);
    let v = divide.declare_var("v", ClassicalType::Uint(2), 0).unwrap();
    let z = divide.declare_var("z", ClassicalType::Uint(2), 0).unwrap();
    divide.x(0).unwrap().measure(0, 0).unwrap().x(1).unwrap();
    divide
        .store(
            Target::Var(v),
            Expr::binary(Div, Expr::uint(1), Expr::var(z)),
        )
        .unwrap();
    // `x q0; z = 1; while (1 / z == 1) { if (c0) {} else { z = 0; x q1 } }`: `x q1`
    // is queued after the last read in the body, and the `while` check that follows
    // the nested block divides by zero after running it.
    let mut tail = Circuit::new(2, 1);
    let z = tail.declare_var("z", ClassicalType::Uint(2), 1).unwrap();
    let check = Condition::expr(Expr::binary(
        Eq,
        Expr::binary(Div, Expr::uint(1), Expr::var(z)),
        Expr::uint(1),
    ));
    tail.x(0).unwrap();
    tail.while_loop(
        check,
        vec![Op::IfElse {
            condition: Condition::bit(0, true),
            then_ops: vec![],
            else_ops: vec![
                Op::Store {
                    target: Target::Var(z),
                    value: Expr::uint(0),
                },
                gate(Gate::X, 1),
            ],
        }],
    )
    .unwrap();
    // (circuit, noise, fusion) -> (P(q0 = 1), P(q1 = 1)) after the error.
    let cases = [
        (&divide, true, false, (1.0, 1.0)),
        (&divide, true, true, (1.0, 1.0)),
        (&tail, false, false, (1.0, 1.0)),
        (&tail, true, false, (1.0, 1.0)),
        (&tail, true, true, (1.0, 1.0)),
    ];
    for (c, noisy, fuse, want) in cases {
        for shared in [false, true] {
            let mut s = session(Kind::StateVector, 2, 5, fuse, noisy.then(kraus));
            if shared {
                s.share_classical_of(c).unwrap();
            }
            assert_eq!(s.apply(c), Err(qcore_sim::SimError::DivisionByZero));
            let got = (s.probability(0).unwrap(), s.probability(1).unwrap());
            assert_eq!(got, want, "noisy {noisy}, fuse {fuse}, shared {shared}");
        }
    }
}

/// A noisy state-vector session reads a measurement made in a nested block at the
/// `while` check right after it, as a noiseless one does: `x q0; while (c0 == 0) {
/// if (c1) {} else { n = n + 1; measure q0 -> c0 } }` runs once (it looped until
/// `LoopLimit` before #235). The Kraus channel sits on `h`, which the circuit
/// does not use, so only the trajectory path differs.
#[test]
fn noisy_sessions_read_measurements_made_in_a_nested_block() {
    let idle = || {
        NoiseModel::new()
            .with_gate_error(KrausChannel::amplitude_damping(0.05).unwrap(), &["h"], None)
            .unwrap()
    };
    let mut c = Circuit::new(1, 2);
    let n = c.declare_var("n", ClassicalType::Uint(4), 0).unwrap();
    c.x(0).unwrap();
    c.while_loop(
        Condition::bit(0, false),
        vec![Op::IfElse {
            condition: Condition::bit(1, true),
            then_ops: vec![],
            else_ops: vec![
                Op::Store {
                    target: Target::Var(n),
                    value: Expr::binary(Add, Expr::var(n), Expr::uint(1)),
                },
                Op::Measure { qubit: 0, clbit: 0 },
            ],
        }],
    )
    .unwrap();
    for fuse in [false, true] {
        for noisy in [false, true] {
            for shared in [false, true] {
                let what = format!("fuse {fuse}, noisy {noisy}, shared {shared}");
                let mut s = session(Kind::StateVector, 1, 5, fuse, noisy.then(idle));
                if shared {
                    s.share_classical_of(&c).unwrap();
                }
                assert_eq!(s.apply(&c), Ok(vec![true, false]), "{what}");
                if shared {
                    assert_eq!(s.value(n), Ok(1), "{what}");
                }
            }
        }
    }
}
