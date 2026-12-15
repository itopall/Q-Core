//! The amplitude-estimation circuits must not depend on the thread count, fusion, cache
//! blocking or qubit remapping (the invariants of `qcore-sim/tests/kernel_equivalence.rs`).
//! Fusion changes the rounding, so it is held to 1e-12 against the unfused run; thread
//! count, blocking and remapping are bitwise.

use qcore_algo::{amplitude_estimation, good_state_oracle, grover_power};
use qcore_ir::Circuit;
use qcore_sim::{SimOptions, StateVector};

const FORCED_PARALLEL: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: 0,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

const SEQUENTIAL_FULL_FUSION: SimOptions = SimOptions {
    parallel_min_qubits: usize::MAX,
    ..FORCED_PARALLEL
};

const SINGLE_QUBIT_FUSION: SimOptions = SimOptions {
    fuse_two_qubit: false,
    ..SEQUENTIAL_FULL_FUSION
};

fn circuits() -> Vec<(&'static str, Circuit)> {
    let mut a = Circuit::new(3, 0);
    a.ry(0.9, 0).unwrap().cx(0, 1).unwrap().ry(1.3, 2).unwrap();
    a.h(1).unwrap();
    let oracle = good_state_oracle(3, &[2, 5]).unwrap();
    let mut one = Circuit::new(1, 0);
    one.ry(0.8, 0).unwrap();
    let one_oracle = good_state_oracle(1, &[1]).unwrap();
    vec![
        (
            "estimation m=4, 3 state qubits",
            amplitude_estimation(4, &a, &oracle).unwrap(),
        ),
        (
            "estimation m=5, 1 state qubit",
            amplitude_estimation(5, &one, &one_oracle).unwrap(),
        ),
        ("grover_power k=7", grover_power(&a, &oracle, 7).unwrap()),
    ]
}

fn run(c: &Circuit, threads: usize, options: SimOptions) -> StateVector {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(|| StateVector::from_circuit_with(c, options).unwrap())
}

#[test]
fn results_do_not_depend_on_threads_fusion_blocking_or_remapping() {
    for (name, c) in circuits() {
        let plain = StateVector::from_circuit_with(&c, SimOptions::PLAIN).unwrap();
        for options in [
            SINGLE_QUBIT_FUSION,
            SEQUENTIAL_FULL_FUSION,
            SimOptions::default(),
            FORCED_PARALLEL,
        ] {
            let got = StateVector::from_circuit_with(&c, options).unwrap();
            for (x, y) in got.amplitudes().iter().zip(plain.amplitudes()) {
                assert!((x - y).norm() < 1e-12, "{name}: {options:?}");
            }
        }

        // Bitwise: thread count, and parallel against sequential with the same fusion.
        assert_eq!(
            run(&c, 1, FORCED_PARALLEL),
            run(&c, 4, FORCED_PARALLEL),
            "{name}"
        );
        assert_eq!(
            run(&c, 1, FORCED_PARALLEL),
            StateVector::from_circuit_with(&c, SEQUENTIAL_FULL_FUSION).unwrap(),
            "{name}"
        );

        // Bitwise: blocking and remapping against the unblocked run of the same options.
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
                        "{name}: {base:?}, block_qubits = {block_qubits}, remap_min_qubits = {remap_min_qubits}"
                    );
                }
            }
        }
        for threads in [1, 4] {
            let options = SimOptions {
                block_qubits: 3,
                remap_min_qubits: 0,
                ..FORCED_PARALLEL
            };
            assert_eq!(
                run(&c, threads, options),
                run(&c, 1, FORCED_PARALLEL),
                "{name}: blocked parallel on {threads} threads"
            );
        }
    }
}
