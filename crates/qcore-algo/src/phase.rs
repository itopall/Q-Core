//! Quantum phase estimation in Qiskit's layout (`docs/variational.md`, D5; owner
//! decision 2), the same circuit as `qiskit.circuit.library.phase_estimation`.
//!
//! The evaluation qubits are `0..m`, the target register follows them. After Hadamards
//! on the evaluation qubits, evaluation qubit `j` controls `U^{2^j}`, so the evaluation
//! register holds `Σ_k e^{2πi φ k} |k⟩` (little-endian `k`) for an eigenphase `φ`. Qiskit
//! then applies the inverse QFT and reverses the evaluation qubits. That pair equals the
//! gates of [`crate::append_inverse_qft`] without its swaps, applied to the evaluation
//! qubits in reverse order, which this module uses. The outcome therefore reads `φ·2^m`
//! with evaluation qubit 0 as the **most** significant bit: count keys equal Qiskit's,
//! and [`phase_from_bits`] decodes them.

use crate::controlled::append_controlled;
use crate::{check_register, AlgoError};
use qcore_ir::{Circuit, Qubit};
use std::f64::consts::PI;

/// The phase-estimation circuit for `unitary` with `num_evaluation` evaluation qubits:
/// `num_evaluation + unitary.num_qubits()` qubits, the evaluation qubits first, and
/// `num_evaluation` classical bits for measuring them (clbit `j` for evaluation qubit
/// `j`; no measurement is included). `U^{2^j}` is the controlled unitary repeated
/// `2^j` times, so the circuit has `2^m − 1` controlled copies; for an evolution whose
/// powers have a cheaper form, use [`phase_estimation_powers`].
///
/// The target register starts in `|0…0⟩`: to estimate the phase of another state,
/// prepare it on qubits `num_evaluation..` before these ops.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// and with [`AlgoError::NotControllable`] when `unitary` holds a measurement, reset or
/// control flow.
pub fn phase_estimation(num_evaluation: usize, unitary: &Circuit) -> Result<Circuit, AlgoError> {
    check_register(num_evaluation)?;
    let m = num_evaluation;
    let mut c = Circuit::new(m + unitary.num_qubits(), m);
    let targets: Vec<Qubit> = (m..m + unitary.num_qubits()).collect();
    for q in 0..m {
        c.h(q)?;
    }
    for j in 0..m {
        for _ in 0..(1u64 << j) {
            append_controlled(&mut c, unitary, j, &targets)?;
        }
    }
    append_reversed_inverse_qft(&mut c, m)?;
    Ok(c)
}

/// As [`phase_estimation`], with `powers[j]` the circuit for `U^{2^j}` given by the
/// caller (for example a Trotter evolution over `2^j·t`), applied once each.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// [`AlgoError::RegisterMismatch`] when `powers` does not hold `num_evaluation`
/// circuits or their widths differ, and [`AlgoError::NotControllable`] as
/// [`phase_estimation`].
pub fn phase_estimation_powers(
    num_evaluation: usize,
    powers: &[Circuit],
) -> Result<Circuit, AlgoError> {
    check_register(num_evaluation)?;
    let m = num_evaluation;
    if powers.len() != m {
        return Err(AlgoError::RegisterMismatch {
            expected: m,
            got: powers.len(),
        });
    }
    let width = powers[0].num_qubits();
    if let Some(p) = powers.iter().find(|p| p.num_qubits() != width) {
        return Err(AlgoError::RegisterMismatch {
            expected: width,
            got: p.num_qubits(),
        });
    }
    let mut c = Circuit::new(m + width, m);
    let targets: Vec<Qubit> = (m..m + width).collect();
    for q in 0..m {
        c.h(q)?;
    }
    for (j, power) in powers.iter().enumerate() {
        append_controlled(&mut c, power, j, &targets)?;
    }
    append_reversed_inverse_qft(&mut c, m)?;
    Ok(c)
}

/// The phase `k / 2^m` that the evaluation register value `bits` stands for (bit `j` of
/// `bits` is clbit `j`, i.e. evaluation qubit `j`; `m = num_evaluation`). Evaluation
/// qubit 0 is the most significant bit of `k`, so a count key such as `"110"` (clbit 2
/// first) is `bits = 0b110`, `k = 0b011` and the phase 3/8.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// and with [`AlgoError::MaskOutOfRange`] when `bits` does not fit in it.
pub fn phase_from_bits(bits: u64, num_evaluation: usize) -> Result<f64, AlgoError> {
    check_register(num_evaluation)?;
    crate::error::check_mask(bits, num_evaluation)?;
    let k = bits.reverse_bits() >> (64 - num_evaluation);
    Ok(k as f64 / 2f64.powi(num_evaluation as i32))
}

/// Qiskit's inverse QFT followed by its reversal of the qubits `0..m`: the gates of
/// [`crate::append_inverse_qft`] without the swaps, on the qubits in reverse order.
fn append_reversed_inverse_qft(c: &mut Circuit, m: usize) -> Result<(), AlgoError> {
    let qubits: Vec<Qubit> = (0..m).rev().collect();
    for j in 0..m {
        for k in 0..j {
            c.cp(-PI / 2f64.powi((j - k) as i32), qubits[k], qubits[j])?;
        }
        c.h(qubits[j])?;
    }
    Ok(())
}
