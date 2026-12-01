//! Quantum Fourier transform, matching Qiskit's `QFTGate` (swaps included).
//!
//! On `qubits` read as a little-endian integer, `QFT|x⟩ = 2^{-n/2} Σ_k e^{2πi·xk/2^n} |k⟩`.

use crate::AlgoError;
use qcore_ir::{Circuit, IrError, Qubit};
use std::f64::consts::PI;

/// Rotation angle between qubits `distance` positions apart.
fn angle(distance: usize) -> f64 {
    PI / 2f64.powi(distance as i32)
}

/// Appends the QFT on `qubits` (`qubits[0]` is the least significant bit).
pub fn append_qft(c: &mut Circuit, qubits: &[Qubit]) -> Result<(), IrError> {
    let n = qubits.len();
    for j in (0..n).rev() {
        c.h(qubits[j])?;
        for k in (0..j).rev() {
            c.cp(angle(j - k), qubits[k], qubits[j])?;
        }
    }
    for i in 0..n / 2 {
        c.swap(qubits[i], qubits[n - 1 - i])?;
    }
    Ok(())
}

/// Appends the inverse QFT: the gates of [`append_qft`] in reverse order with negated angles.
pub fn append_inverse_qft(c: &mut Circuit, qubits: &[Qubit]) -> Result<(), IrError> {
    let n = qubits.len();
    for i in 0..n / 2 {
        c.swap(qubits[i], qubits[n - 1 - i])?;
    }
    for j in 0..n {
        for k in 0..j {
            c.cp(-angle(j - k), qubits[k], qubits[j])?;
        }
        c.h(qubits[j])?;
    }
    Ok(())
}

/// QFT on a fresh `n`-qubit register (`n` classical bits for measuring).
pub fn qft(n: usize) -> Result<Circuit, AlgoError> {
    if n == 0 {
        return Err(AlgoError::InvalidRegisterSize { n });
    }
    let mut c = Circuit::new(n, n);
    append_qft(&mut c, &(0..n).collect::<Vec<_>>())?;
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;
    use qcore_sim::StateVector;

    /// Circuit preparing basis state |x⟩ on n qubits, then applying the QFT.
    fn qft_of_basis(n: usize, x: usize) -> StateVector {
        let mut c = Circuit::new(n, 0);
        for q in (0..n).filter(|q| x >> q & 1 == 1) {
            c.x(q).unwrap();
        }
        append_qft(&mut c, &(0..n).collect::<Vec<_>>()).unwrap();
        StateVector::from_circuit(&c).unwrap()
    }

    #[test]
    fn qft_of_basis_states_matches_definition() {
        for n in 1..=5 {
            let dim = 1usize << n;
            for x in 0..dim {
                let sv = qft_of_basis(n, x);
                for (k, a) in sv.amplitudes().iter().enumerate() {
                    let phase = 2.0 * PI * ((x * k) % dim) as f64 / dim as f64;
                    let expected = Complex64::from_polar(1.0 / (dim as f64).sqrt(), phase);
                    assert!((a - expected).norm() < 1e-12, "n={n} x={x} k={k}");
                }
            }
        }
    }

    #[test]
    fn inverse_qft_undoes_qft() {
        let n = 5;
        let qubits: Vec<_> = (0..n).collect();
        let mut c = Circuit::new(n, 0);
        c.h(0)
            .unwrap()
            .ry(0.7, 2)
            .unwrap()
            .x(4)
            .unwrap()
            .cx(4, 1)
            .unwrap();
        let before = StateVector::from_circuit(&c).unwrap();
        append_qft(&mut c, &qubits).unwrap();
        append_inverse_qft(&mut c, &qubits).unwrap();
        let after = StateVector::from_circuit(&c).unwrap();
        for (a, b) in before.amplitudes().iter().zip(after.amplitudes()) {
            assert!((a - b).norm() < 1e-12);
        }
    }

    #[test]
    fn qft_on_a_subregister_leaves_other_qubits_alone() {
        // QFT on qubits [1, 2] of |x⟩ with q0 = 1: q0 must stay 1.
        let mut c = Circuit::new(3, 0);
        c.x(0).unwrap();
        append_qft(&mut c, &[1, 2]).unwrap();
        let p = StateVector::from_circuit(&c).unwrap().probabilities();
        let q0_one: f64 = p
            .iter()
            .enumerate()
            .filter(|(i, _)| i & 1 == 1)
            .map(|(_, p)| p)
            .sum();
        assert!((q0_one - 1.0).abs() < 1e-12);
    }

    #[test]
    fn zero_qubits_is_an_error() {
        assert_eq!(qft(0), Err(AlgoError::InvalidRegisterSize { n: 0 }));
    }
}
