//! The Simon circuits must give bitwise-identical states under every execution mode of
//! the state-vector kernels: fusion, forced parallelism, cache blocking and qubit remapping
//! (the modes `qcore-sim/tests/kernel_equivalence.rs` checks for random circuits).
//!
//! The thread count is not varied here: that needs a rayon pool, which this crate does
//! not depend on.

use qcore_algo::simon;
use qcore_sim::{SimOptions, StateVector};

const SINGLE_QUBIT_FUSION: SimOptions = SimOptions {
    fuse: true,
    ..SimOptions::PLAIN
};

const SEQUENTIAL_FULL_FUSION: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    ..SimOptions::PLAIN
};

const FORCED_PARALLEL: SimOptions = SimOptions {
    parallel_min_qubits: 0,
    ..SEQUENTIAL_FULL_FUSION
};

#[test]
fn simon_circuits_agree_across_kernels_blocking_and_remapping() {
    for (n, secret) in [(3, 0b110), (4, 0b1011), (4, 0b1000), (5, 0b10110)] {
        let c = simon(n, secret).unwrap();
        let plain = StateVector::from_circuit_with(&c, SimOptions::PLAIN).unwrap();
        // The state reads as the algorithm intends: uniform on y·s = 0.
        let mask = (1usize << n) - 1;
        let mut marginal = vec![0.0; 1 << n];
        for (i, p) in plain.probabilities().iter().enumerate() {
            marginal[i & mask] += p;
        }
        for (y, p) in marginal.iter().enumerate() {
            let want = if (y as u64 & secret).count_ones().is_multiple_of(2) {
                2f64.powi(1 - n as i32)
            } else {
                0.0
            };
            assert!((p - want).abs() < 1e-12, "n={n} s={secret:#b} y={y}");
        }
        for base in [
            SimOptions::PLAIN,
            SINGLE_QUBIT_FUSION,
            SEQUENTIAL_FULL_FUSION,
            FORCED_PARALLEL,
        ] {
            let unblocked = StateVector::from_circuit_with(&c, base).unwrap();
            let dev = unblocked
                .amplitudes()
                .iter()
                .zip(plain.amplitudes())
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f64::max);
            assert!(dev < 1e-12, "n={n} s={secret:#b} {base:?}: {dev:e}");
            for block_qubits in [1, 2, 3, 2 * n - 1] {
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
                        "n={n} s={secret:#b} {base:?} block_qubits={block_qubits} remap={remap_min_qubits}"
                    );
                }
            }
        }
    }
}
