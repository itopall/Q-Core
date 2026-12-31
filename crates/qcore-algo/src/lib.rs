//! Reference algorithms (Bell, GHZ, Deutsch-Jozsa, Bernstein-Vazirani, QFT, Grover, QAOA,
//! Trotter evolution, controlled circuits, phase estimation, iterative phase estimation).
//!
//! Circuits here carry no measurements, so callers can inspect the final state
//! or append measurements themselves.

pub mod amplitude;
pub mod controlled;
mod error;
pub mod grover;
pub mod oracle;
pub mod phase;
pub mod qaoa;
pub mod qft;
pub mod shor;
pub mod simon;
pub mod trotter;

pub use amplitude::{
    amplitude_estimation, amplitude_from_bits, good_state_oracle, grover_operator, grover_power,
    mlae, AmplitudeEstimate, PowerCount,
};
pub use controlled::{append_controlled, controlled};
pub use error::AlgoError;
pub use grover::{grover, grover_optimal_iterations, grover_success_probability};
pub use oracle::{bernstein_vazirani, deutsch_jozsa, DjOracle};
pub use phase::{
    iterative_phase_estimation, iterative_phase_estimation_from, phase_estimation,
    phase_estimation_powers, phase_estimation_powers_from, phase_from_bits,
};
pub use qaoa::{cut_value, maxcut_observable, qaoa_maxcut, Edge};
pub use qft::{append_inverse_qft, append_qft, qft};
pub use shor::{
    default_evaluation_qubits, factors_from_order, iterative_order_finding, modular_multiplier,
    order_finding, order_from_bits,
};
pub use simon::{simon, simon_recover};
pub use trotter::{append_trotter, trotter, TrotterOrder, MAX_SUZUKI_ORDER};

use qcore_ir::{Circuit, IrError};

/// Largest register the bitmask-based algorithms accept (masks are `u64`).
pub const MAX_MASK_QUBITS: usize = 63;

/// Checks `1 <= n <= MAX_MASK_QUBITS`.
pub(crate) fn check_register(n: usize) -> Result<(), AlgoError> {
    if n == 0 || n > MAX_MASK_QUBITS {
        return Err(AlgoError::InvalidRegisterSize { n });
    }
    Ok(())
}

/// GHZ state `(|0…0⟩ + |1…1⟩)/√2` on `n` qubits, with `n` classical bits for measuring.
///
/// Fails with [`IrError::QubitOutOfRange`] when `n == 0`.
pub fn ghz(n: usize) -> Result<Circuit, IrError> {
    let mut c = Circuit::new(n, n);
    c.h(0)?;
    for q in 1..n {
        c.cx(q - 1, q)?;
    }
    Ok(c)
}

/// Bell state `(|00⟩ + |11⟩)/√2`.
pub fn bell() -> Circuit {
    ghz(2).expect("two-qubit GHZ is always valid")
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_sim::StateVector;
    use std::f64::consts::FRAC_1_SQRT_2;

    fn assert_ghz_amplitudes(n: usize) {
        let sv = StateVector::from_circuit(&ghz(n).unwrap()).unwrap();
        let last = (1usize << n) - 1;
        for (i, a) in sv.amplitudes().iter().enumerate() {
            let expected = if i == 0 || i == last {
                FRAC_1_SQRT_2
            } else {
                0.0
            };
            assert!(
                (a.re - expected).abs() < 1e-12 && a.im.abs() < 1e-12,
                "n={n} i={i} a={a}"
            );
        }
    }

    #[test]
    fn bell_amplitudes() {
        let sv = StateVector::from_circuit(&bell()).unwrap();
        let expected = [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2];
        for (a, e) in sv.amplitudes().iter().zip(expected) {
            assert!((a.re - e).abs() < 1e-12 && a.im.abs() < 1e-12);
        }
    }

    #[test]
    fn ghz_amplitudes_for_several_sizes() {
        for n in 1..=8 {
            assert_ghz_amplitudes(n);
        }
    }

    #[test]
    fn ghz_zero_qubits_is_an_error() {
        assert!(matches!(ghz(0), Err(IrError::QubitOutOfRange { .. })));
    }
}
