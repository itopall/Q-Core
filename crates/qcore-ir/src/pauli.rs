//! Pauli strings and real-weighted sums of them (Hermitian observables).
//!
//! Labels follow Qiskit: the rightmost character acts on qubit 0, so `"XIZ"` is
//! `X` on qubit 2 and `Z` on qubit 0.

use crate::IrError;

/// Tensor product of I, X, Y, Z on up to 64 qubits, stored as X and Z bit masks
/// (`Y` sets both bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PauliString {
    num_qubits: usize,
    x_mask: u64,
    z_mask: u64,
}

impl PauliString {
    /// Parses a Qiskit-style label such as `"XIZY"`.
    pub fn from_label(label: &str) -> Result<Self, IrError> {
        let num_qubits = label.chars().count();
        if num_qubits > 64 {
            return Err(IrError::TooManyPauliQubits { num_qubits });
        }
        let (mut x_mask, mut z_mask) = (0u64, 0u64);
        // Rightmost character is qubit 0.
        for (q, ch) in label.chars().rev().enumerate() {
            let bit = 1u64 << q;
            match ch {
                'I' => {}
                'X' => x_mask |= bit,
                'Z' => z_mask |= bit,
                'Y' => {
                    x_mask |= bit;
                    z_mask |= bit;
                }
                _ => {
                    return Err(IrError::InvalidPauliLabel {
                        label: label.to_owned(),
                    })
                }
            }
        }
        Ok(Self {
            num_qubits,
            x_mask,
            z_mask,
        })
    }

    /// The identity on `num_qubits` qubits.
    pub fn identity(num_qubits: usize) -> Result<Self, IrError> {
        if num_qubits > 64 {
            return Err(IrError::TooManyPauliQubits { num_qubits });
        }
        Ok(Self {
            num_qubits,
            x_mask: 0,
            z_mask: 0,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Qubits carrying X or Y.
    pub fn x_mask(&self) -> u64 {
        self.x_mask
    }

    /// Qubits carrying Z or Y.
    pub fn z_mask(&self) -> u64 {
        self.z_mask
    }

    /// Number of Y factors.
    pub fn num_y(&self) -> u32 {
        (self.x_mask & self.z_mask).count_ones()
    }

    /// The Qiskit-style label (qubit 0 rightmost).
    pub fn label(&self) -> String {
        (0..self.num_qubits)
            .rev()
            .map(|q| match (self.x_mask >> q & 1, self.z_mask >> q & 1) {
                (0, 0) => 'I',
                (1, 0) => 'X',
                (0, 1) => 'Z',
                _ => 'Y',
            })
            .collect()
    }
}

/// `Σ_k c_k P_k` with real coefficients, all on the same number of qubits.
#[derive(Clone, Debug, PartialEq)]
pub struct Observable {
    num_qubits: usize,
    terms: Vec<(f64, PauliString)>,
}

impl Observable {
    /// Builds an observable from `(label, coefficient)` pairs.
    pub fn from_labels(terms: &[(&str, f64)]) -> Result<Self, IrError> {
        let parsed = terms
            .iter()
            .map(|&(label, c)| PauliString::from_label(label).map(|p| (c, p)))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_terms(parsed)
    }

    /// Builds an observable from `(coefficient, Pauli string)` pairs.
    pub fn from_terms(terms: Vec<(f64, PauliString)>) -> Result<Self, IrError> {
        let first = terms.first().ok_or(IrError::EmptyObservable)?;
        let num_qubits = first.1.num_qubits();
        for (c, p) in &terms {
            if !c.is_finite() {
                return Err(IrError::NonFiniteCoefficient);
            }
            if p.num_qubits() != num_qubits {
                return Err(IrError::PauliSizeMismatch {
                    expected: num_qubits,
                    got: p.num_qubits(),
                });
            }
        }
        Ok(Self { num_qubits, terms })
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn terms(&self) -> &[(f64, PauliString)] {
        &self.terms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_round_trip_and_qubit_order() {
        let p = PauliString::from_label("XIZY").unwrap();
        assert_eq!(p.num_qubits(), 4);
        // Y on qubit 0, Z on qubit 1, X on qubit 3.
        assert_eq!(p.x_mask(), 0b1001);
        assert_eq!(p.z_mask(), 0b0011);
        assert_eq!(p.num_y(), 1);
        assert_eq!(p.label(), "XIZY");
    }

    #[test]
    fn invalid_labels_are_rejected() {
        assert!(matches!(
            PauliString::from_label("XA"),
            Err(IrError::InvalidPauliLabel { .. })
        ));
        assert_eq!(
            PauliString::from_label(&"I".repeat(65)).unwrap_err(),
            IrError::TooManyPauliQubits { num_qubits: 65 }
        );
    }

    #[test]
    fn observable_validation() {
        assert_eq!(
            Observable::from_labels(&[]).unwrap_err(),
            IrError::EmptyObservable
        );
        assert_eq!(
            Observable::from_labels(&[("ZZ", 1.0), ("Z", 1.0)]).unwrap_err(),
            IrError::PauliSizeMismatch {
                expected: 2,
                got: 1
            }
        );
        assert_eq!(
            Observable::from_labels(&[("ZZ", f64::NAN)]).unwrap_err(),
            IrError::NonFiniteCoefficient
        );
        let o = Observable::from_labels(&[("ZZ", -0.5), ("II", 0.5)]).unwrap();
        assert_eq!(o.num_qubits(), 2);
        assert_eq!(o.terms().len(), 2);
    }
}
