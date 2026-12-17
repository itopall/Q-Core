//! The optimised kernels, gate fusion and the parallel path must agree with a naive
//! reference simulator (the pre-optimisation algorithm), and parallel results must
//! not depend on the thread count.

use num_complex::Complex64;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use qcore_ir::{Angle, BinaryOp, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target};
use qcore_sim::gates::matrix;
use qcore_sim::{
    Backend, DensityMatrix, KrausChannel, NoiseModel, PauliChannel, SeededRng, SimError,
    SimOptions, StateVector, StateVectorBackend,
};

/// Straightforward loops over every index: slow, obviously correct.
fn reference(circuit: &Circuit) -> Vec<Complex64> {
    let mut a = vec![Complex64::new(0.0, 0.0); 1 << circuit.num_qubits()];
    a[0] = Complex64::new(1.0, 0.0);
    for op in circuit.ops() {
        match *op {
            Op::Gate { gate, target } => {
                let m = matrix(gate).unwrap();
                let bit = 1 << target;
                for i in 0..a.len() {
                    if i & bit == 0 {
                        let (x, y) = (a[i], a[i | bit]);
                        a[i] = m[0][0] * x + m[0][1] * y;
                        a[i | bit] = m[1][0] * x + m[1][1] * y;
                    }
                }
            }
            Op::Cx { control, target } => {
                for i in 0..a.len() {
                    if i >> control & 1 == 1 && i >> target & 1 == 0 {
                        a.swap(i, i | 1 << target);
                    }
                }
            }
            Op::Cz { a: p, b: q } => {
                for (i, x) in a.iter_mut().enumerate() {
                    if i >> p & 1 == 1 && i >> q & 1 == 1 {
                        *x = -*x;
                    }
                }
            }
            Op::Swap { a: p, b: q } => {
                for i in 0..a.len() {
                    if i >> p & 1 == 1 && i >> q & 1 == 0 {
                        a.swap(i, i ^ (1 << p) ^ (1 << q));
                    }
                }
            }
            Op::Mcp { ref qubits, lambda } => {
                let phase = Complex64::from_polar(1.0, lambda.value().unwrap());
                let mask = qubits.iter().fold(0, |m, &q| m | 1 << q);
                for (i, x) in a.iter_mut().enumerate() {
                    if i & mask == mask {
                        *x *= phase;
                    }
                }
            }
            Op::Measure { .. }
            | Op::Reset { .. }
            | Op::Delay { .. }
            | Op::Barrier
            | Op::IfElse { .. }
            | Op::While { .. }
            | Op::For { .. }
            | Op::Switch { .. }
            | Op::Store { .. }
            | Op::Break
            | Op::Continue => {
                unreachable!()
            }
        }
    }
    a
}

fn max_deviation(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

fn op(n: usize) -> impl Strategy<Value = Op> {
    let angle = (-7.0f64..7.0).prop_map(Angle::Value);
    let gate = prop_oneof![
        Just(Gate::X),
        Just(Gate::Y),
        Just(Gate::Z),
        Just(Gate::H),
        Just(Gate::S),
        Just(Gate::Tdg),
        angle.clone().prop_map(Gate::Rx),
        angle.clone().prop_map(Gate::Ry),
        angle.clone().prop_map(Gate::Rz),
        angle.prop_map(Gate::Phase),
    ];
    let single = (gate, 0..n).prop_map(|(gate, target)| Op::Gate { gate, target });
    let pair = (0..n, 0..n, -7.0f64..7.0)
        .prop_filter("distinct", |(a, b, _)| a != b)
        .prop_flat_map(|(a, b, l)| {
            prop_oneof![
                Just(Op::Cx {
                    control: a,
                    target: b
                }),
                Just(Op::Cz { a, b }),
                Just(Op::Swap { a, b }),
                Just(Op::Mcp {
                    qubits: vec![a, b],
                    lambda: Angle::Value(l)
                }),
            ]
        });
    let multi = (
        prop::sample::subsequence((0..n).collect::<Vec<_>>(), 1..=n),
        prop_oneof![Just(std::f64::consts::PI), -7.0f64..7.0],
    )
        .prop_map(|(qubits, l)| Op::Mcp {
            qubits,
            lambda: Angle::Value(l),
        });
    prop_oneof![5 => single, 4 => pair, 1 => multi]
}

/// 2 to `max_n` qubits; 15 lets the highest qubit exceed the 2^12-amplitude block.
fn circuit(max_n: usize, max_ops: usize) -> impl Strategy<Value = Circuit> {
    (2usize..=max_n).prop_flat_map(move |n| {
        prop::collection::vec(op(n), 0..max_ops).prop_map(move |ops| {
            let mut c = Circuit::new(n, 0);
            for op in ops {
                c.push(op).unwrap();
            }
            c
        })
    })
}

const FORCED_PARALLEL: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: 0,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

const SINGLE_QUBIT_FUSION: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: false,
    parallel_min_qubits: usize::MAX,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

const SEQUENTIAL_FULL_FUSION: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: usize::MAX,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

/// Forced parallel with tiny chunks, so blocking and remapping run on small circuits.
const BLOCKED_PARALLEL: SimOptions = SimOptions {
    block_qubits: 3,
    remap_min_qubits: 0,
    ..FORCED_PARALLEL
};

/// [`BLOCKED_PARALLEL`] without remapping.
const BLOCKED_PARALLEL_NO_REMAP: SimOptions = SimOptions {
    remap_min_qubits: usize::MAX,
    ..BLOCKED_PARALLEL
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(160))]

    #[test]
    fn every_execution_mode_matches_the_reference(c in circuit(15, 40)) {
        let want = reference(&c);
        for options in [
            SimOptions::PLAIN,
            SINGLE_QUBIT_FUSION,
            SEQUENTIAL_FULL_FUSION,
            SimOptions::default(),
            FORCED_PARALLEL,
            BLOCKED_PARALLEL,
            BLOCKED_PARALLEL_NO_REMAP,
        ] {
            let got = StateVector::from_circuit_with(&c, options).unwrap();
            let d = max_deviation(got.amplitudes(), &want);
            prop_assert!(d < 1e-12, "{options:?}: deviation {d:e}");
        }
    }
}

#[test]
fn unfused_sequential_kernels_reproduce_the_reference_exactly() {
    // Same arithmetic per amplitude, so not even rounding differs (no fusion).
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for _ in 0..64 {
        let c = circuit(10, 40).new_tree(&mut runner).unwrap().current();
        let got = StateVector::from_circuit_with(&c, SimOptions::PLAIN).unwrap();
        let want = reference(&c);
        // Mcp via from_polar(π) vs exact negation is the one intended difference.
        assert!(max_deviation(got.amplitudes(), &want) < 1e-15);
    }
}

#[test]
fn parallel_results_do_not_depend_on_the_thread_count() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for _ in 0..8 {
        let mut c = circuit(16, 120).new_tree(&mut runner).unwrap().current();
        if c.num_qubits() < 12 {
            c = Circuit::new(16, 0);
            for q in 0..16 {
                c.h(q).unwrap().rz(0.1 * q as f64, q).unwrap();
            }
            for q in 0..15 {
                c.cx(q, q + 1).unwrap().cp(0.3, 15 - q, q).unwrap();
            }
        }
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| StateVector::from_circuit_with(&c, FORCED_PARALLEL).unwrap())
        };
        // Bitwise equality, not a tolerance.
        assert_eq!(run(1), run(4));
        assert_eq!(
            run(1),
            StateVector::from_circuit_with(&c, SEQUENTIAL_FULL_FUSION).unwrap()
        );
    }
}

#[test]
fn fusion_respects_measurements_and_resets() {
    // Gates before and after a mid-circuit measurement on the same qubit must not fuse across it.
    let mut c = Circuit::new(2, 3);
    c.h(0).unwrap().t(0).unwrap().measure(0, 0).unwrap();
    c.h(0)
        .unwrap()
        .x(1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .measure(1, 1)
        .unwrap();
    c.reset(0)
        .unwrap()
        .ry(1.1, 0)
        .unwrap()
        .measure(0, 2)
        .unwrap();
    for seed in 0..200 {
        let shot = |options| {
            StateVectorBackend::default()
                .with_options(options)
                .run_shot(&c, &mut SeededRng::new(seed))
                .unwrap()
        };
        assert_eq!(
            shot(SimOptions::PLAIN),
            shot(SimOptions::default()),
            "seed {seed}"
        );
    }
}

#[test]
fn simd_and_scalar_builds_are_bitwise_identical() {
    // No FMA: the AVX2 loops must round exactly like the scalar ones, on every CPU.
    // (On a CPU without AVX2 both runs take the scalar path and the test is trivial.)
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for _ in 0..48 {
        let c = circuit(15, 80).new_tree(&mut runner).unwrap().current();
        for base in [
            SimOptions::PLAIN,
            SINGLE_QUBIT_FUSION,
            SEQUENTIAL_FULL_FUSION,
            FORCED_PARALLEL,
        ] {
            let with = SimOptions { simd: true, ..base };
            let without = SimOptions {
                simd: false,
                ..base
            };
            assert_eq!(
                StateVector::from_circuit_with(&c, with).unwrap(),
                StateVector::from_circuit_with(&c, without).unwrap(),
                "{base:?}"
            );
        }
    }
}

#[test]
fn cache_blocking_is_bitwise_identical_to_unblocked_execution() {
    // Same arithmetic per amplitude in the same order, chunk by chunk; remapping only
    // moves amplitudes exactly and restores the qubit order at the end.
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for _ in 0..48 {
        let c = circuit(15, 80).new_tree(&mut runner).unwrap().current();
        let n = c.num_qubits();
        for base in [
            SimOptions::PLAIN,
            SINGLE_QUBIT_FUSION,
            SEQUENTIAL_FULL_FUSION,
            FORCED_PARALLEL,
        ] {
            let unblocked = StateVector::from_circuit_with(&c, base).unwrap();
            for block_qubits in [1, 2, 3, n - 1] {
                for remap_min_qubits in [usize::MAX, 0] {
                    let blocked = StateVector::from_circuit_with(
                        &c,
                        SimOptions {
                            block_qubits,
                            remap_min_qubits,
                            ..base
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        blocked, unblocked,
                        "{base:?}, block_qubits = {block_qubits}, remap_min_qubits = {remap_min_qubits}"
                    );
                }
            }
        }
    }
}

#[test]
fn blocked_parallel_results_do_not_depend_on_the_thread_count() {
    let mut runner = proptest::test_runner::TestRunner::deterministic();
    for _ in 0..8 {
        let c = circuit(16, 120).new_tree(&mut runner).unwrap().current();
        for options in [BLOCKED_PARALLEL, BLOCKED_PARALLEL_NO_REMAP] {
            let run = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| StateVector::from_circuit_with(&c, options).unwrap())
            };
            assert_eq!(run(1), run(4), "{options:?}");
        }
    }
}

#[test]
fn cache_blocking_flushes_before_measurements_and_resets() {
    // Local gates queued before a mid-circuit measurement must reach the state first.
    let mut c = Circuit::new(5, 4);
    c.h(0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .ry(0.7, 2)
        .unwrap()
        .measure(1, 0)
        .unwrap();
    c.h(1)
        .unwrap()
        .cx(1, 2)
        .unwrap()
        .cx(2, 4)
        .unwrap()
        .measure(2, 1)
        .unwrap();
    c.reset(0)
        .unwrap()
        .rx(1.3, 0)
        .unwrap()
        .cx(0, 3)
        .unwrap()
        .measure(0, 2)
        .unwrap();
    c.cp(0.4, 1, 3)
        .unwrap()
        .h(3)
        .unwrap()
        .measure(3, 3)
        .unwrap();
    for seed in 0..200 {
        let shot = |options| {
            StateVectorBackend::default()
                .with_options(options)
                .run_shot(&c, &mut SeededRng::new(seed))
                .unwrap()
        };
        let unblocked = shot(SimOptions::PLAIN);
        for block_qubits in [1, 2, 3] {
            for remap_min_qubits in [usize::MAX, 0] {
                assert_eq!(
                    shot(SimOptions {
                        block_qubits,
                        remap_min_qubits,
                        ..SimOptions::PLAIN
                    }),
                    unblocked,
                    "seed {seed}, block_qubits = {block_qubits}, remap_min_qubits = {remap_min_qubits}"
                );
            }
            assert_eq!(
                shot(SimOptions {
                    block_qubits,
                    ..BLOCKED_PARALLEL
                }),
                shot(SimOptions {
                    block_qubits: 0,
                    ..BLOCKED_PARALLEL
                }),
                "seed {seed}, block_qubits = {block_qubits} (fused, parallel)"
            );
        }
    }
}

#[test]
fn remapping_restores_the_qubit_order_before_measurements_and_resets() {
    // Long stretches on the high qubits of an 8-qubit register make the parallel path
    // (chunks of at most 2^3 amplitudes) remap; measurements and resets in between
    // must see the original qubit order.
    let mut c = Circuit::new(8, 6);
    for layer in 0..3 {
        for q in 0..8 {
            c.ry(0.3 + 0.1 * (q + layer) as f64, q).unwrap();
        }
        for _ in 0..4 {
            c.cx(7, 6).unwrap().cp(0.7, 5, 7).unwrap().h(6).unwrap();
            c.cx(4, 5).unwrap().rz(0.4, 4).unwrap().cx(6, 4).unwrap();
        }
        c.measure(6, 2 * layer).unwrap().reset(5).unwrap();
        c.h(5)
            .unwrap()
            .cx(5, 0)
            .unwrap()
            .measure(0, 2 * layer + 1)
            .unwrap();
    }
    for seed in 0..200 {
        let shot = |options| {
            StateVectorBackend::default()
                .with_options(options)
                .run_shot(&c, &mut SeededRng::new(seed))
                .unwrap()
        };
        let unblocked = shot(FORCED_PARALLEL);
        for block_qubits in [1, 2, 3] {
            assert_eq!(
                shot(SimOptions {
                    block_qubits,
                    remap_min_qubits: 0,
                    ..FORCED_PARALLEL
                }),
                unblocked,
                "seed {seed}, block_qubits = {block_qubits}"
            );
        }
    }
}

#[test]
fn adjoint_gradients_do_not_depend_on_threads_or_simd() {
    // Every parametric op kind, shared parameters and coefficients other than 1.
    let n = 14;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.h(q).unwrap();
        c.ry(Angle::param(q % 5), q).unwrap();
    }
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
        c.rz(
            Angle::Param {
                index: (q + 1) % 5,
                coeff: -0.5,
            },
            q + 1,
        )
        .unwrap();
        c.rx(Angle::param(q % 3), q).unwrap();
        c.p(Angle::param(4), q).unwrap();
    }
    c.mcp(Angle::param(2), &[0, 5, 13]).unwrap();
    c.cp(Angle::param(1), 3, 9).unwrap();
    let values = [0.31, -1.2, 0.77, 2.05, -0.4];
    let observable = qcore_ir::Observable::from_labels(&[
        ("ZIIIIIIIIIIIIZ", 0.7),
        ("IIIIXXIIIIIIII", -0.3),
        ("IIYIIIIIIZIIII", 0.25),
        ("IIIIIIIIIIIIII", 1.5),
    ])
    .unwrap();
    let grad = |options: SimOptions| {
        StateVector::adjoint_gradient(&c, &observable, &values, options).unwrap()
    };
    let in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| grad(FORCED_PARALLEL))
    };
    let reference = grad(SimOptions::PLAIN);
    assert!(reference.gradient.iter().all(|g| g.abs() > 1e-6));
    // Bitwise equality, not a tolerance.
    assert_eq!(in_pool(1), reference);
    assert_eq!(in_pool(4), reference);
    assert_eq!(grad(SEQUENTIAL_FULL_FUSION), reference);
}

#[test]
fn hessians_and_metrics_do_not_depend_on_threads_or_simd() {
    // Every parametric op kind, a parameter used several times and coefficients other
    // than 1 (docs/variational-extensions.md, D4).
    let n = 12;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.h(q).unwrap();
        c.ry(Angle::param(q % 3), q).unwrap();
    }
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
        c.rz(
            Angle::Param {
                index: (q + 1) % 3,
                coeff: -0.5,
            },
            q + 1,
        )
        .unwrap();
    }
    c.rx(Angle::param(2), 4).unwrap();
    c.p(Angle::param(1), 7).unwrap();
    c.mcp(Angle::param(0), &[0, 5, 11]).unwrap();
    c.cp(Angle::param(2), 3, 9).unwrap();
    let values = [0.31, -1.2, 0.77];
    let observable = qcore_ir::Observable::from_labels(&[
        ("ZIIIIIIIIIIZ", 0.7),
        ("IIIIXXIIIIII", -0.3),
        ("IIYIIIIIZIII", 0.25),
    ])
    .unwrap();
    let both = |options: SimOptions| {
        (
            StateVector::adjoint_hessian(&c, &observable, &values, options).unwrap(),
            StateVector::metric_tensor(&c, &values, options).unwrap(),
        )
    };
    let in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| both(FORCED_PARALLEL))
    };
    let reference = both(SimOptions::PLAIN);
    assert!(reference.0.hessian.iter().all(|h| h.abs() > 1e-9));
    assert!(reference.1.iter().all(|g| g.abs() > 1e-9));
    // Bitwise equality, not a tolerance.
    assert_eq!(in_pool(1), reference);
    assert_eq!(in_pool(4), reference);
    assert_eq!(both(SEQUENTIAL_FULL_FUSION), reference);
}

/// The ops of [`carried_state_circuit`] after its first layer: a stretch on the high
/// qubits chosen by `c0`, a loop body run once per value of `n` below 4, a
/// measurement into `c1`, and an `x q3` when the carried `c2` is set.
fn carried_state_tail(c0: bool, n: u64, c2: bool) -> Vec<Op> {
    let g = |gate, target| Op::Gate { gate, target };
    let stretch = |a: usize, b: usize| {
        vec![
            Op::Cx {
                control: a,
                target: b,
            },
            g(Gate::H, b),
            g(Gate::Ry(Angle::from(0.4)), a),
            Op::Cx {
                control: b,
                target: 4,
            },
        ]
    };
    let mut ops = if c0 { stretch(7, 6) } else { stretch(5, 7) };
    for _ in n..4 {
        ops.extend([
            Op::Cx {
                control: 7,
                target: 6,
            },
            g(Gate::H, 6),
            g(Gate::Ry(Angle::from(0.2)), 5),
        ]);
    }
    ops.push(Op::Measure { qubit: 6, clbit: 1 });
    if c2 {
        ops.push(g(Gate::X, 3));
    }
    ops
}

/// An 8-qubit circuit whose path depends on the carried register (`c0`, `c2`) and the
/// carried variable `n`; [`carried_state_tail`] is its straight-line path.
fn carried_state_circuit() -> Circuit {
    let mut c = Circuit::new(8, 3);
    let n = c.declare_var("n", ClassicalType::Uint(3), 0).unwrap();
    for q in 0..8 {
        c.ry(0.3 + 0.1 * q as f64, q).unwrap();
    }
    let branch = |c0| carried_state_tail(c0, 4, false)[..4].to_vec();
    c.if_else(Condition::bit(0, true), branch(true), branch(false))
        .unwrap();
    let mut body = carried_state_tail(true, 3, false)[4..7].to_vec();
    body.push(Op::Store {
        target: Target::Var(n),
        value: Expr::binary(BinaryOp::Add, Expr::var(n), Expr::uint(1)),
    });
    c.while_loop(
        Condition::expr(Expr::binary(BinaryOp::Lt, Expr::var(n), Expr::uint(4))),
        body,
    )
    .unwrap();
    c.measure(6, 1).unwrap();
    c.if_else(
        Condition::bit(2, true),
        vec![Op::Gate {
            gate: Gate::X,
            target: 3,
        }],
        vec![],
    )
    .unwrap();
    c
}

#[test]
fn carried_classical_state_runs_do_not_depend_on_the_execution_mode() {
    // M16 (`docs/session-state.md`, D5): a run on a register and variables carried
    // from earlier calls stays bitwise independent of the thread count, blocking and
    // remapping, and equal to the straight-line circuit of the path they select.
    let c = carried_state_circuit();
    let carried: [([bool; 3], u64); 4] = [
        ([false, false, false], 0),
        ([true, false, true], 2),
        ([false, true, true], 3),
        ([true, true, false], 4),
    ];
    let run = |circuit: &Circuit, options, threads: usize, seed, bits: [bool; 3], n: &[u64]| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut sv = StateVector::zero_with(8, options).unwrap();
                let (mut bits, mut values) = (bits.to_vec(), n.to_vec());
                sv.run_circuit_carrying(circuit, &mut SeededRng::new(seed), &mut bits, &mut values)
                    .unwrap();
                (sv, bits, values)
            })
    };
    for (bits, n) in carried {
        let mut straight = Circuit::new(8, 3);
        for q in 0..8 {
            straight.ry(0.3 + 0.1 * q as f64, q).unwrap();
        }
        for op in carried_state_tail(bits[0], n, bits[2]) {
            straight.push(op).unwrap();
        }
        for seed in 0..40 {
            let want = run(&c, FORCED_PARALLEL, 1, seed, bits, &[n]);
            // The loop leaves `n` at 4 whatever it started at (at most 4).
            assert_eq!(want.2, [4]);
            for (options, threads) in [
                (FORCED_PARALLEL, 4),
                (BLOCKED_PARALLEL, 1),
                (BLOCKED_PARALLEL, 4),
                (BLOCKED_PARALLEL_NO_REMAP, 4),
                (
                    SimOptions {
                        block_qubits: 2,
                        ..BLOCKED_PARALLEL
                    },
                    3,
                ),
            ] {
                assert_eq!(
                    run(&c, options, threads, seed, bits, &[n]),
                    want,
                    "{bits:?}, n = {n}, seed {seed}, {options:?}, {threads} threads"
                );
            }
            let (sv, register, _) = run(&straight, FORCED_PARALLEL, 1, seed, bits, &[]);
            assert_eq!(
                (sv, register),
                (want.0, want.1),
                "{bits:?}, n = {n}, seed {seed}"
            );
        }
    }
}

/// [`carried_state_circuit`] with a `Float` counter (`x < 4.0`, `x = x + 1.0`) in
/// place of the `uint` one and the last condition read through `Index` (M21,
/// `docs/classical-extensions.md`): it takes the same path, so the same ops.
fn carried_float_state_circuit() -> Circuit {
    let uint = carried_state_circuit();
    let mut c = Circuit::new(8, 3);
    let x = c.declare_float_var("x", 0.0).unwrap();
    let mut replaced = 0;
    for op in uint.ops() {
        let op = match op {
            Op::While { body, .. } => {
                replaced += 1;
                let mut body = body.clone();
                body.pop();
                body.push(Op::Store {
                    target: Target::Var(x),
                    value: Expr::binary(BinaryOp::Add, Expr::var(x), Expr::float(1.0)),
                });
                Op::While {
                    condition: Condition::expr(Expr::binary(
                        BinaryOp::Lt,
                        Expr::var(x),
                        Expr::float(4.0),
                    )),
                    body,
                }
            }
            Op::IfElse {
                condition: Condition::Register { clbits, .. },
                then_ops,
                else_ops,
            } if clbits == &[2] => {
                replaced += 1;
                Op::IfElse {
                    condition: Condition::expr(Expr::index(
                        Expr::register(vec![0, 1, 2]),
                        Expr::uint(2),
                    )),
                    then_ops: then_ops.clone(),
                    else_ops: else_ops.clone(),
                }
            }
            op => op.clone(),
        };
        c.push(op).unwrap();
    }
    assert_eq!(replaced, 2, "the loop and the c[2] condition");
    c
}

#[test]
fn float_and_index_runs_equal_the_uint_runs_in_every_execution_mode() {
    // M21: a float counter and an `Index` condition steer the run exactly as the uint
    // counter and the register condition do, so every mode gives the uint run's state
    // and register bitwise, and the float ends at 4.0.
    let (uint, float) = (carried_state_circuit(), carried_float_state_circuit());
    let run = |circuit: &Circuit, options, threads: usize, seed, bits: [bool; 3], v: u64| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut sv = StateVector::zero_with(8, options).unwrap();
                let (mut bits, mut values) = (bits.to_vec(), vec![v]);
                sv.run_circuit_carrying(circuit, &mut SeededRng::new(seed), &mut bits, &mut values)
                    .unwrap();
                (sv, bits, values)
            })
    };
    for (bits, n) in [([true, false, true], 1u64), ([false, true, false], 3)] {
        for seed in 0..10 {
            let want = run(&uint, FORCED_PARALLEL, 1, seed, bits, n);
            for (options, threads) in [
                (FORCED_PARALLEL, 1),
                (FORCED_PARALLEL, 4),
                (BLOCKED_PARALLEL, 4),
                (BLOCKED_PARALLEL_NO_REMAP, 3),
            ] {
                let got = run(&float, options, threads, seed, bits, (n as f64).to_bits());
                assert_eq!(
                    (&got.0, &got.1),
                    (&want.0, &want.1),
                    "{bits:?}, n = {n}, seed {seed}, {options:?}, {threads} threads"
                );
                assert_eq!(got.2, [4.0f64.to_bits()]);
            }
        }
    }
}

#[test]
fn carried_classical_state_density_matrix_runs_do_not_depend_on_the_execution_mode() {
    // The density matrix runs its passes on a 2n-qubit vector with the same options,
    // so the same independence holds for runs on a carried classical state.
    let c = carried_state_circuit();
    let run = |options, threads: usize, seed, bits: [bool; 3], n: u64| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut dm = DensityMatrix::zero_with(8, options).unwrap();
                let (mut bits, mut values) = (bits.to_vec(), vec![n]);
                dm.run_circuit_carrying(&c, &mut SeededRng::new(seed), &mut bits, &mut values)
                    .unwrap();
                (dm, bits, values)
            })
    };
    for (bits, n) in [([true, false, true], 2), ([false, true, false], 0)] {
        for seed in 0..4 {
            let want = run(FORCED_PARALLEL, 1, seed, bits, n);
            for (options, threads) in [
                (FORCED_PARALLEL, 4),
                (BLOCKED_PARALLEL, 4),
                (BLOCKED_PARALLEL_NO_REMAP, 3),
            ] {
                assert_eq!(
                    run(options, threads, seed, bits, n),
                    want,
                    "{bits:?}, n = {n}, seed {seed}, {options:?}, {threads} threads"
                );
            }
        }
    }
}

/// The engines whose kernels go through a blocked run: the state vector, and the
/// density matrix's 2n-qubit vector.
trait Blocked: Clone + PartialEq + std::fmt::Debug {
    fn zero(n: usize, options: SimOptions) -> Self;
    fn run(
        &mut self,
        c: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut SeededRng,
    ) -> Result<Vec<bool>, SimError>;
}

impl Blocked for StateVector {
    fn zero(n: usize, options: SimOptions) -> Self {
        StateVector::zero_with(n, options).unwrap()
    }

    fn run(
        &mut self,
        c: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut SeededRng,
    ) -> Result<Vec<bool>, SimError> {
        match noise {
            Some(m) => self.run_circuit_with_noise(c, m, rng),
            None => self.run_circuit(c, rng),
        }
    }
}

impl Blocked for DensityMatrix {
    fn zero(n: usize, options: SimOptions) -> Self {
        DensityMatrix::zero_with(n, options).unwrap()
    }

    fn run(
        &mut self,
        c: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut SeededRng,
    ) -> Result<Vec<bool>, SimError> {
        match noise {
            Some(m) => self.run_circuit_with_noise(c, m, rng),
            None => self.run_circuit(c, rng),
        }
    }
}

/// A circuit that fails part-way on `n` qubits, the error it fails with, and the ops
/// it runs before the error as a straight-line circuit.
struct Failing {
    circuit: Circuit,
    error: SimError,
    ran: Circuit,
}

/// The loop limit [`failing_circuits`] runs under, so the loop fails after three passes.
const FAILING_LOOP_LIMIT: u64 = 3;

/// Two circuits on `n` qubits that fail part-way, after a layer on every qubit, a
/// measurement of the top qubit and a stretch on qubits 0–2 whose `mcp` the fuser
/// cannot absorb (so with blocking, kernels are waiting in the run when the error is
/// found): a division by zero, and a `while` loop on that stretch that never ends.
fn failing_circuits(n: usize) -> [Failing; 2] {
    let mcp = |lambda: f64| Op::Mcp {
        qubits: vec![0, 1, 2],
        lambda: Angle::from(lambda),
    };
    let stretch = vec![
        Op::Gate {
            gate: Gate::H,
            target: 0,
        },
        Op::Cx {
            control: 0,
            target: 1,
        },
        Op::Gate {
            gate: Gate::Ry(Angle::from(0.5)),
            target: 2,
        },
        mcp(0.9),
        Op::Cx {
            control: 1,
            target: 0,
        },
    ];
    let start = || {
        let mut c = Circuit::new(n, 1);
        for q in 0..n {
            c.ry(0.3 + 0.1 * q as f64, q).unwrap();
        }
        c.measure(n - 1, 0).unwrap();
        for op in &stretch {
            c.push(op.clone()).unwrap();
        }
        c
    };

    let ran = start();
    let mut divide = start();
    let v = divide.declare_var("v", ClassicalType::Uint(2), 0).unwrap();
    let z = divide.declare_var("z", ClassicalType::Uint(2), 0).unwrap();
    divide
        .store(
            Target::Var(v),
            Expr::binary(BinaryOp::Div, Expr::uint(1), Expr::var(z)),
        )
        .unwrap()
        .x(n - 1)
        .unwrap();

    let body = stretch[..3]
        .iter()
        .cloned()
        .chain([mcp(0.4)])
        .collect::<Vec<_>>();
    let mut looped = start();
    for _ in 0..FAILING_LOOP_LIMIT {
        for op in &body {
            looped.push(op.clone()).unwrap();
        }
    }
    let mut forever = start();
    let i = forever.declare_var("i", ClassicalType::Uint(2), 0).unwrap();
    forever
        .while_loop(
            Condition::expr(Expr::binary(BinaryOp::Lt, Expr::var(i), Expr::uint(3))),
            body,
        )
        .unwrap()
        .x(n - 1)
        .unwrap();

    [
        Failing {
            circuit: divide,
            error: SimError::DivisionByZero,
            ran,
        },
        Failing {
            circuit: forever,
            error: SimError::LoopLimit {
                max: FAILING_LOOP_LIMIT,
            },
            ran: looped,
        },
    ]
}

/// Runs `fail.circuit` from |0…0⟩ (it must fail with `fail.error`), then `next` on the
/// same state and generator; returns the state after the failure, and the state and
/// register after `next`.
fn after_failure<E: Blocked>(
    n: usize,
    options: SimOptions,
    fail: &Failing,
    next: &Circuit,
    noise: Option<&NoiseModel>,
    seed: u64,
) -> (E, E, Vec<bool>) {
    let mut state = E::zero(n, options);
    let mut rng = SeededRng::new(seed);
    assert_eq!(
        state.run(&fail.circuit, noise, &mut rng),
        Err(fail.error.clone()),
        "{options:?}"
    );
    let failed = state.clone();
    let bits = state.run(next, noise, &mut rng).unwrap();
    (failed, state, bits)
}

/// For each `(reference, modes)`: every mode leaves, after each failing circuit, and
/// after the next run, bitwise the state (and register) the reference leaves. Without
/// fusion and noise, the state after the failure is the state after the ops it ran.
fn check_failed_runs<E: Blocked>(
    n: usize,
    next: &Circuit,
    families: &[(SimOptions, Vec<SimOptions>)],
) {
    let limit = |o: SimOptions| SimOptions {
        max_while_iterations: FAILING_LOOP_LIMIT,
        ..o
    };
    let kraus = NoiseModel::new()
        .with_gate_error(
            KrausChannel::amplitude_damping(0.2).unwrap(),
            &["h", "ry"],
            None,
        )
        .unwrap();
    let pauli = NoiseModel::new()
        .with_gate_error(
            PauliChannel::depolarizing(1, 0.3).unwrap(),
            &["h", "ry"],
            None,
        )
        .unwrap();
    for fail in &failing_circuits(n) {
        for noise in [None, Some(&kraus), Some(&pauli)] {
            for seed in 0..6 {
                for (reference, modes) in families {
                    let want = after_failure::<E>(n, limit(*reference), fail, next, noise, seed);
                    if noise.is_none() && !reference.fuse {
                        let mut ran = E::zero(n, limit(*reference));
                        ran.run(&fail.ran, None, &mut SeededRng::new(seed)).unwrap();
                        assert_eq!(want.0, ran, "{:?}, seed {seed}", fail.error);
                    }
                    for &options in modes {
                        assert_eq!(
                            after_failure::<E>(n, limit(options), fail, next, noise, seed),
                            want,
                            "{:?}, noise {}, seed {seed}, {options:?}",
                            fail.error,
                            noise.is_some()
                        );
                    }
                }
            }
        }
    }
}

/// `o` without fusion.
const fn unfused(o: SimOptions) -> SimOptions {
    SimOptions {
        fuse: false,
        fuse_two_qubit: false,
        ..o
    }
}

#[test]
fn a_failed_run_leaves_the_same_state_for_every_block_size() {
    // #231: a run that fails part-way (`DivisionByZero`, `LoopLimit`) applies the
    // kernels waiting in its blocked run before it returns, so the state it leaves,
    // and the state after the next run, do not depend on the block size or
    // remapping; noiseless, noisy (pre-sampled Paulis) and on the Kraus trajectory.
    let mut next = Circuit::new(8, 2);
    next.x(7).unwrap().h(0).unwrap().cx(0, 5).unwrap();
    next.measure(0, 0).unwrap().measure(5, 1).unwrap();
    check_failed_runs::<StateVector>(
        8,
        &next,
        &[
            (
                SimOptions::PLAIN,
                vec![
                    SimOptions {
                        block_qubits: 4,
                        ..SimOptions::PLAIN
                    },
                    SimOptions {
                        block_qubits: 2,
                        ..SimOptions::PLAIN
                    },
                    unfused(BLOCKED_PARALLEL),
                    unfused(BLOCKED_PARALLEL_NO_REMAP),
                ],
            ),
            (
                FORCED_PARALLEL,
                vec![
                    BLOCKED_PARALLEL,
                    BLOCKED_PARALLEL_NO_REMAP,
                    SimOptions {
                        block_qubits: 2,
                        ..BLOCKED_PARALLEL
                    },
                    SimOptions {
                        block_qubits: 4,
                        ..SEQUENTIAL_FULL_FUSION
                    },
                ],
            ),
        ],
    );
}

#[test]
fn a_failed_density_matrix_run_leaves_the_same_state_for_every_block_size() {
    // The density matrix queues its passes in the blocked run of its 8-qubit vector:
    // a pass on qubits (q, q + 4) waits there once the chunk holds both (block size 5
    // or 6, sequential), and every pass waits with remapping. Its reads flush that run
    // first, so before #231 the passes a failed run left queued showed in `==` and
    // were carried into the next call rather than read in the wrong order.
    let mut next = Circuit::new(4, 2);
    next.x(3).unwrap().h(0).unwrap().cx(0, 2).unwrap();
    next.measure(0, 0).unwrap().measure(2, 1).unwrap();
    check_failed_runs::<DensityMatrix>(
        4,
        &next,
        &[
            (
                SimOptions::PLAIN,
                vec![
                    SimOptions {
                        block_qubits: 6,
                        ..SimOptions::PLAIN
                    },
                    SimOptions {
                        block_qubits: 5,
                        ..SimOptions::PLAIN
                    },
                    unfused(BLOCKED_PARALLEL),
                ],
            ),
            (
                FORCED_PARALLEL,
                vec![
                    BLOCKED_PARALLEL,
                    SimOptions {
                        block_qubits: 6,
                        ..SEQUENTIAL_FULL_FUSION
                    },
                ],
            ),
        ],
    );
}
