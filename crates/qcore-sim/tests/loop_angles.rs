//! M21: a `for` loop's value in gate angles (`Angle::Loop`, `docs/classical-extensions.md`
//! D3). The cursor binds a loop angle when it hands the gate out, so a run is bitwise the
//! straight-line circuit of the gates its path executed, with the same draws, in every
//! execution mode.

use qcore_ir::{Angle, Circuit, Condition, Expr, Gate, LoopRange, Op, Target, UnaryOp};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, MpsBackend, NoiseModel, PauliChannel, SeededRng,
    SimError, SimOptions, StabilizerBackend, StabilizerState, StateVector, StateVectorBackend,
};

const FORCED_PARALLEL: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: 0,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

const BLOCKED_PARALLEL: SimOptions = SimOptions {
    block_qubits: 3,
    remap_min_qubits: 0,
    ..FORCED_PARALLEL
};

const BLOCKED_PARALLEL_NO_REMAP: SimOptions = SimOptions {
    remap_min_qubits: usize::MAX,
    ..BLOCKED_PARALLEL
};

const UNFUSED: SimOptions = SimOptions {
    fuse: false,
    fuse_two_qubit: false,
    ..FORCED_PARALLEL
};

const N: usize = 8;

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

/// An angle `offset + coeff × v` of the loop `up` levels out: an `Angle::Loop`, or the
/// number the run must bind it to (`v` given), computed here on its own.
type Angle2 = dyn Fn(u8, f64, f64) -> Angle;

/// The body of the inner loop for outer value `i` and inner value `j`.
fn inner(a: &Angle2) -> Vec<Op> {
    vec![
        gate(Gate::Rz(a(0, -0.3, 0.1)), 1),
        Op::Mcp {
            qubits: vec![1, 6],
            lambda: a(1, 0.45, 0.0),
        },
        gate(Gate::Rx(a(1, 1.1, -0.4)), 5),
        Op::Cx {
            control: 5,
            target: 2,
        },
        gate(Gate::Phase(a(0, 0.2, 0.3)), 7),
    ]
}

/// The outer body: a layer, the inner loop over `5, 3, 1` (a negative step), a
/// mid-circuit measurement that later gates read (so no run samples terminally).
fn outer(a: &Angle2, inner_loop: Vec<Op>) -> Vec<Op> {
    let mut ops = vec![gate(Gate::Ry(a(0, 0.7, 0.2)), 0)];
    for q in 0..N {
        ops.push(gate(Gate::H, q));
    }
    ops.push(Op::Cx {
        control: 0,
        target: 3,
    });
    ops.extend(inner_loop);
    ops.push(Op::Measure { qubit: 3, clbit: 0 });
    ops.push(Op::IfElse {
        condition: Condition::bit(0, true),
        then_ops: vec![gate(Gate::Ry(a(0, -0.15, 0.0)), 4)],
        else_ops: vec![],
    });
    ops
}

const OUTER: LoopRange = LoopRange {
    start: -1,
    stop: 5,
    step: 2,
};
const INNER: LoopRange = LoopRange {
    start: 5,
    stop: 0,
    step: -2,
};

/// The circuit with loop angles, and the same circuit unrolled with the angles bound. The
/// unrolled ops sit in a `for` of one iteration, so both circuits take the per-shot
/// loop paths (a circuit without loops may sample a shot another way).
fn circuits() -> (Circuit, Circuit) {
    let mut looped = Circuit::new(N, 2);
    let loop_angle: &Angle2 = &|up, coeff, offset| Angle::Loop { up, coeff, offset };
    let inner_loop = Op::For {
        range: INNER,
        body: inner(loop_angle),
    };
    looped
        .for_loop(OUTER, outer(loop_angle, vec![inner_loop]))
        .unwrap();
    looped.measure(4, 1).unwrap();

    let mut unrolled_ops = Vec::new();
    for i in [-1i64, 1, 3] {
        let mut inner_ops = Vec::new();
        for j in [5i64, 3, 1] {
            let at = move |up: u8, coeff: f64, offset: f64| {
                let v = [j, i][usize::from(up)];
                Angle::Value(offset + coeff * v as f64)
            };
            inner_ops.extend(inner(&at));
        }
        let at_i = move |_: u8, coeff: f64, offset: f64| Angle::Value(offset + coeff * i as f64);
        unrolled_ops.extend(outer(&at_i, inner_ops));
    }
    let mut unrolled = Circuit::new(N, 2);
    unrolled
        .for_loop(LoopRange::new(0, 1), unrolled_ops)
        .unwrap();
    unrolled.measure(4, 1).unwrap();
    (looped, unrolled)
}

fn noise() -> NoiseModel {
    NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.02).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.03).unwrap())
        .unwrap()
}

fn sv_run(
    circuit: &Circuit,
    options: SimOptions,
    threads: usize,
    seed: u64,
    noisy: bool,
) -> (StateVector, Vec<bool>) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| {
            let mut sv = StateVector::zero_with(N, options).unwrap();
            let mut rng = SeededRng::new(seed);
            let bits = if noisy {
                sv.run_circuit_with_noise(circuit, &noise(), &mut rng)
            } else {
                sv.run_circuit(circuit, &mut rng)
            }
            .unwrap();
            (sv, bits)
        })
}

#[test]
fn a_loop_angle_run_is_bitwise_the_unrolled_run_in_every_execution_mode() {
    let (looped, unrolled) = circuits();
    for noisy in [false, true] {
        for seed in 0..6 {
            // Fusion on and off round differently; each mode against itself unrolled and
            // against the single-threaded run.
            let reference = sv_run(&unrolled, FORCED_PARALLEL, 1, seed, noisy);
            for (options, threads) in [
                (FORCED_PARALLEL, 1),
                (FORCED_PARALLEL, 4),
                (UNFUSED, 2),
                (BLOCKED_PARALLEL, 4),
                (BLOCKED_PARALLEL_NO_REMAP, 3),
            ] {
                let got = sv_run(&looped, options, threads, seed, noisy);
                let want = sv_run(&unrolled, options, threads, seed, noisy);
                if options.fuse {
                    assert_eq!(
                        got, reference,
                        "seed {seed}, {options:?}, {threads} threads"
                    );
                }
                assert_eq!(
                    got, want,
                    "seed {seed}, noisy {noisy}, {options:?}, {threads} threads"
                );
            }
        }
    }
}

#[test]
fn the_density_matrix_and_every_backend_see_the_bound_gates() {
    let (looped, unrolled) = circuits();
    for seed in 0..3 {
        let run = |c: &Circuit| {
            let mut dm = DensityMatrix::zero_with(N, FORCED_PARALLEL).unwrap();
            let bits = dm
                .run_circuit_with_noise(c, &noise(), &mut SeededRng::new(seed))
                .unwrap();
            (dm, bits)
        };
        assert_eq!(run(&looped), run(&unrolled), "seed {seed}");
    }
    let backends: Vec<Box<dyn Backend>> = vec![
        Box::new(StateVectorBackend::default()),
        Box::new(StateVectorBackend::default().with_noise(noise())),
        Box::new(MpsBackend::default()),
        Box::new(MpsBackend::default().with_noise(noise())),
        Box::new(DensityMatrixBackend::default().with_noise(noise())),
    ];
    for backend in backends {
        let shots = |c: &Circuit| {
            let mut out = Vec::new();
            backend
                .run_shots(c, 40, &mut SeededRng::new(9), &mut |b| out.push(b.to_vec()))
                .unwrap();
            out
        };
        assert_eq!(shots(&looped), shots(&unrolled), "{}", backend.name());
    }
}

fn rx(angle: Angle) -> Op {
    gate(Gate::Rx(angle), 0)
}

fn one_qubit_state(c: &Circuit) -> StateVector {
    let mut sv = StateVector::zero(c.num_qubits()).unwrap();
    sv.run_circuit(c, &mut SeededRng::new(1)).unwrap();
    sv
}

#[test]
fn jumps_and_while_bodies_keep_the_loop_value() {
    let not0 = Op::Store {
        target: Target::Clbit(0),
        value: Expr::unary(UnaryOp::LogicNot, Expr::clbit(0)),
    };
    // Every other iteration continues before its gate; a 1 in c[1] breaks at i = 4.
    let mut c = Circuit::new(1, 2);
    c.for_loop(
        LoopRange::new(0, 10),
        vec![
            not0,
            Op::IfElse {
                condition: Condition::bit(0, true),
                then_ops: vec![Op::Continue],
                else_ops: vec![],
            },
            Op::IfElse {
                condition: Condition::bit(1, true),
                then_ops: vec![Op::Break],
                else_ops: vec![],
            },
            rx(Angle::loop_var(0.5)),
            Op::Store {
                target: Target::Clbit(1),
                value: Expr::bool(true),
            },
        ],
    )
    .unwrap();
    // i = 0 continues, i = 1 runs rx(0.5) and sets c[1], i = 2 continues, i = 3 breaks.
    let mut want = Circuit::new(1, 2);
    want.push(rx(Angle::Value(0.5))).unwrap();
    assert_eq!(one_qubit_state(&c), one_qubit_state(&want));

    // A `while` inside a `for` does not count as a level: `up` 0 is the `for`.
    let mut c = Circuit::new(1, 1);
    c.for_loop(
        LoopRange {
            start: 1,
            stop: 4,
            step: 1,
        },
        vec![
            Op::Store {
                target: Target::Clbit(0),
                value: Expr::bool(false),
            },
            Op::While {
                condition: Condition::bit(0, false),
                body: vec![
                    rx(Angle::loop_var(1.0)),
                    Op::Store {
                        target: Target::Clbit(0),
                        value: Expr::bool(true),
                    },
                ],
            },
        ],
    )
    .unwrap();
    let mut want = Circuit::new(1, 1);
    for v in [1.0, 2.0, 3.0] {
        want.push(rx(Angle::Value(v))).unwrap();
    }
    assert_eq!(one_qubit_state(&c), one_qubit_state(&want));
}

#[test]
fn the_stabilizer_refuses_any_loop_angle_before_it_runs() {
    // A quarter turn in every iteration is Clifford, but the value is known only when
    // the loop runs: the program is refused when it compiles.
    let mut c = Circuit::new(1, 1);
    c.for_loop(
        LoopRange::new(0, 3),
        vec![gate(
            Gate::Rz(Angle::loop_var(std::f64::consts::FRAC_PI_2)),
            0,
        )],
    )
    .unwrap();
    c.measure(0, 0).unwrap();
    assert!(matches!(
        StabilizerState::check_clifford(&c),
        Err(SimError::NotClifford { .. })
    ));
    assert!(matches!(
        StabilizerBackend::default().run_shot(&c, &mut SeededRng::new(0)),
        Err(SimError::NotClifford { .. })
    ));
}

#[test]
fn a_loop_body_run_on_its_own_fails_at_a_loop_angle() {
    let mut body = Circuit::loop_body(1, 1);
    body.h(0).unwrap();
    body.push(rx(Angle::loop_var(1.0))).unwrap();
    let mut sv = StateVector::zero(1).unwrap();
    assert_eq!(
        sv.run_circuit(&body, &mut SeededRng::new(0)),
        Err(SimError::LoopVarOutOfScope { up: 0 })
    );
    let mut dm = DensityMatrix::zero(1).unwrap();
    assert_eq!(
        dm.run_circuit(&body, &mut SeededRng::new(0)),
        Err(SimError::LoopVarOutOfScope { up: 0 })
    );
}
