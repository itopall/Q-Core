//! Order-finding circuits (#249) must not depend on fusion, SIMD, cache blocking or
//! qubit remapping (the invariants `qcore-sim`'s `tests/kernel_equivalence.rs` checks for
//! random circuits). The thread count is checked there: `qcore-algo` has no `rayon`
//! to size a pool with.

use qcore_algo::order_finding;
use qcore_ir::Circuit;
use qcore_sim::{SimOptions, StateVector};

const PLAIN: SimOptions = SimOptions::PLAIN;

const SEQUENTIAL_FULL_FUSION: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: usize::MAX,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

const FORCED_PARALLEL: SimOptions = SimOptions {
    parallel_min_qubits: 0,
    ..SEQUENTIAL_FULL_FUSION
};

/// `h`, many multi-controlled phases, X-conjugated controls and a reversed inverse QFT
/// on a register that starts in `|1⟩`.
fn circuits() -> Vec<Circuit> {
    [(7, 15, 6), (2, 21, 5), (2, 15, 4)]
        .into_iter()
        .map(|(a, n, m)| order_finding(a, n, m).unwrap())
        .collect()
}

#[test]
fn every_execution_mode_agrees_with_unfused_sequential_execution() {
    for c in circuits() {
        let want = StateVector::from_circuit_with(&c, PLAIN).unwrap();
        for options in [
            SimOptions {
                fuse: true,
                fuse_two_qubit: false,
                ..PLAIN
            },
            SEQUENTIAL_FULL_FUSION,
            SimOptions::default(),
            FORCED_PARALLEL,
        ] {
            let got = StateVector::from_circuit_with(&c, options).unwrap();
            let d = got
                .amplitudes()
                .iter()
                .zip(want.amplitudes())
                .map(|(x, y)| (x - y).norm())
                .fold(0.0, f64::max);
            assert!(d < 1e-12, "{} qubits, {options:?}: {d:e}", c.num_qubits());
        }
    }
}

#[test]
fn results_are_bitwise_identical_across_fusion_simd_blocking_and_remapping() {
    for c in circuits() {
        let run = |options: SimOptions| StateVector::from_circuit_with(&c, options).unwrap();
        let n = c.num_qubits();
        let base = run(FORCED_PARALLEL);
        assert_eq!(
            base,
            StateVector::from_circuit_with(&c, SEQUENTIAL_FULL_FUSION).unwrap(),
            "{n} qubits: sequential"
        );
        let scalar = SimOptions {
            simd: false,
            ..FORCED_PARALLEL
        };
        assert_eq!(
            base,
            StateVector::from_circuit_with(&c, scalar).unwrap(),
            "{n} qubits: scalar"
        );
        for block_qubits in [1, 2, 3, n - 1] {
            for remap_min_qubits in [usize::MAX, 0] {
                let options = SimOptions {
                    block_qubits,
                    remap_min_qubits,
                    ..FORCED_PARALLEL
                };
                assert_eq!(
                    base,
                    run(options),
                    "{n} qubits: block_qubits = {block_qubits}, remap_min_qubits = {remap_min_qubits}"
                );
            }
        }
    }
}
