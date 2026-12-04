//! Pauli strings and real-weighted sums of them (Hermitian observables).
//!
//! Labels follow Qiskit: the rightmost character acts on qubit 0, so `"XIZ"` is
//! `X` on qubit 2 and `Z` on qubit 0.
//!
//! A term can also be given sparsely, as letters and the qubits they act on, like
//! Qiskit's `SparsePauliOp.from_sparse_list`: the `k`-th letter acts on the `k`-th
//! qubit of the list (list order, not the reversed dense order), so `("XZ", [1, 4])`
//! on five qubits is the dense label `"ZIIXI"`. See [`sparse_label`].

use crate::IrError;

/// The dense label (qubit 0 rightmost) on `num_qubits` qubits of the sparse term whose
/// `k`-th letter acts on `qubits[k]`; every other qubit gets `I`.
///
/// `("ZZ", [1, 2])` on four qubits is `"IZZI"`. An empty label with no qubits is the
/// identity. Errors, checked in this order: a letter other than I, X, Y, Z
/// (`InvalidPauliLabel`), a letter count that differs from the qubit count
/// (`SparsePauliLengthMismatch`), a qubit `≥ num_qubits` (`QubitOutOfRange`) and a
/// qubit listed twice (`DuplicatePauliQubit`). Unlike Qiskit, which zips the two and
/// accepts negative Python indices, both are errors here. Any width is allowed, so the
/// result may be longer than a [`PauliString`] holds.
pub fn sparse_label(num_qubits: usize, label: &str, qubits: &[usize]) -> Result<String, IrError> {
    if !label.chars().all(|c| matches!(c, 'I' | 'X' | 'Y' | 'Z')) {
        return Err(IrError::InvalidPauliLabel {
            label: label.to_owned(),
        });
    }
    let letters = label.chars().count();
    if letters != qubits.len() {
        return Err(IrError::SparsePauliLengthMismatch {
            letters,
            qubits: qubits.len(),
        });
    }
    let mut dense = vec!['I'; num_qubits];
    let mut seen = vec![false; num_qubits];
    for (ch, &q) in label.chars().zip(qubits) {
        if q >= num_qubits {
            return Err(IrError::QubitOutOfRange {
                qubit: q,
                num_qubits,
            });
        }
        if seen[q] {
            return Err(IrError::DuplicatePauliQubit { qubit: q });
        }
        seen[q] = true;
        // Qubit 0 is the rightmost character.
        dense[num_qubits - 1 - q] = ch;
    }
    Ok(dense.into_iter().collect())
}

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

    /// Parses a sparse term on `num_qubits` qubits (at most 64): the `k`-th letter of
    /// `label` acts on `qubits[k]`, as in [`sparse_label`], whose errors it returns.
    pub fn from_sparse(num_qubits: usize, label: &str, qubits: &[usize]) -> Result<Self, IrError> {
        if num_qubits > 64 {
            return Err(IrError::TooManyPauliQubits { num_qubits });
        }
        Self::from_label(&sparse_label(num_qubits, label, qubits)?)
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

    /// Builds an observable on `num_qubits` qubits (at most 64) from sparse
    /// `(letters, qubits, coefficient)` terms, as [`PauliString::from_sparse`]:
    /// `("ZZ", &[1, 2], 1.0)` is `Z` on qubits 1 and 2.
    pub fn from_sparse(
        num_qubits: usize,
        terms: &[(&str, &[usize], f64)],
    ) -> Result<Self, IrError> {
        let parsed = terms
            .iter()
            .map(|&(label, qubits, c)| {
                PauliString::from_sparse(num_qubits, label, qubits).map(|p| (c, p))
            })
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
    fn sparse_terms_follow_list_order() {
        // As Qiskit's `SparsePauliOp.from_sparse_list([("ZX", [1, 4], 1)], 5)`: XIIZI.
        assert_eq!(sparse_label(5, "ZX", &[1, 4]).unwrap(), "XIIZI");
        assert_eq!(sparse_label(4, "ZZ", &[2, 1]).unwrap(), "IZZI");
        assert_eq!(sparse_label(3, "", &[]).unwrap(), "III");
        assert_eq!(
            sparse_label(130, "Y", &[129]).unwrap().chars().next(),
            Some('Y')
        );
        let p = PauliString::from_sparse(4, "XZY", &[3, 1, 0]).unwrap();
        assert_eq!(p, PauliString::from_label("XIZY").unwrap());
        let o = Observable::from_sparse(3, &[("ZZ", &[0, 2], 0.5), ("X", &[1], -1.0)]).unwrap();
        assert_eq!(
            o,
            Observable::from_labels(&[("ZIZ", 0.5), ("IXI", -1.0)]).unwrap()
        );
    }

    #[test]
    fn sparse_term_errors() {
        assert!(matches!(
            sparse_label(3, "ZQ", &[0, 1]),
            Err(IrError::InvalidPauliLabel { .. })
        ));
        assert_eq!(
            sparse_label(3, "ZZ", &[0]).unwrap_err(),
            IrError::SparsePauliLengthMismatch {
                letters: 2,
                qubits: 1
            }
        );
        assert_eq!(
            sparse_label(3, "Z", &[3]).unwrap_err(),
            IrError::QubitOutOfRange {
                qubit: 3,
                num_qubits: 3
            }
        );
        assert_eq!(
            sparse_label(3, "ZX", &[1, 1]).unwrap_err(),
            IrError::DuplicatePauliQubit { qubit: 1 }
        );
        assert_eq!(
            PauliString::from_sparse(65, "Z", &[0]).unwrap_err(),
            IrError::TooManyPauliQubits { num_qubits: 65 }
        );
        assert_eq!(
            Observable::from_sparse(2, &[]).unwrap_err(),
            IrError::EmptyObservable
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
