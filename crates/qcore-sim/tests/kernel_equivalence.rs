//! The optimised kernels, gate fusion and the parallel path must agree with a naive
//! reference simulator (the pre-optimisation algorithm), and parallel results must
//! not depend on the thread count.

use num_complex::Complex64;
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use qcore_ir::{Angle, BinaryOp, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target};
use qcore_sim::gates::matrix;
use qcore_sim::{Backend, DensityMatrix, SeededRng, SimOptions, StateVector, StateVectorBackend};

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
