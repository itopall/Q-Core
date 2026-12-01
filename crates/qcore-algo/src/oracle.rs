//! Deutsch–Jozsa and Bernstein–Vazirani: one oracle query via phase kickback.
//!
//! Layout: input qubits `0..n`, ancilla `n`, and `n` classical bits for the inputs.
//! After the circuit the input register holds a basis state and the ancilla is |−⟩.

use crate::error::check_mask;
use crate::{check_register, AlgoError};
use qcore_ir::Circuit;

/// Oracle `f: {0,1}^n → {0,1}` for Deutsch–Jozsa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DjOracle {
    /// `f(x) = value` for every `x`.
    Constant(bool),
    /// `f(x) = mask · x mod 2`, balanced for any non-zero mask.
    Balanced(u64),
}

/// Builds `x(anc); H⊗(n+1); oracle; H⊗n` for `f(x) = mask · x ⊕ flip`.
fn kickback_circuit(n: usize, mask: u64, flip: bool) -> Result<Circuit, AlgoError> {
    let mut c = Circuit::new(n + 1, n);
    c.x(n)?;
    for q in 0..=n {
        c.h(q)?;
    }
    if flip {
        c.x(n)?;
    }
    for q in (0..n).filter(|q| mask >> q & 1 == 1) {
        c.cx(q, n)?;
    }
    for q in 0..n {
        c.h(q)?;
    }
    Ok(c)
}

/// Deutsch–Jozsa on `n` input qubits.
///
/// The input register ends in |0…0⟩ exactly when the oracle is constant.
pub fn deutsch_jozsa(n: usize, oracle: DjOracle) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    match oracle {
        DjOracle::Constant(value) => kickback_circuit(n, 0, value),
        DjOracle::Balanced(0) => Err(AlgoError::ZeroBalancedMask),
        DjOracle::Balanced(mask) => {
            check_mask(mask, n)?;
            kickback_circuit(n, mask, false)
        }
    }
}

/// Bernstein–Vazirani for `f(x) = secret · x mod 2`; the input register ends in |secret⟩.
pub fn bernstein_vazirani(n: usize, secret: u64) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    check_mask(secret, n)?;
    kickback_circuit(n, secret, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_sim::StateVector;

    /// Probability that the input register (qubits `0..n`) reads `value`.
    fn input_probability(c: &Circuit, n: usize, value: usize) -> f64 {
        let mask = (1usize << n) - 1;
        StateVector::from_circuit(c)
            .unwrap()
            .probabilities()
            .iter()
            .enumerate()
            .filter(|(i, _)| i & mask == value)
            .map(|(_, p)| p)
            .sum()
    }

    #[test]
    fn constant_oracles_give_all_zero() {
        for value in [false, true] {
            let c = deutsch_jozsa(4, DjOracle::Constant(value)).unwrap();
            assert!((input_probability(&c, 4, 0) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn balanced_oracles_never_give_all_zero() {
        for mask in 1..16 {
            let c = deutsch_jozsa(4, DjOracle::Balanced(mask)).unwrap();
            assert!(input_probability(&c, 4, 0) < 1e-12, "mask {mask}");
        }
    }

    #[test]
    fn bv_recovers_every_secret() {
        for secret in 0..32u64 {
            let c = bernstein_vazirani(5, secret).unwrap();
            assert!(
                (input_probability(&c, 5, secret as usize) - 1.0).abs() < 1e-12,
                "secret {secret}"
            );
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert_eq!(
            deutsch_jozsa(3, DjOracle::Balanced(0)),
            Err(AlgoError::ZeroBalancedMask)
        );
        assert_eq!(
            bernstein_vazirani(3, 8),
            Err(AlgoError::MaskOutOfRange { mask: 8, n: 3 })
        );
        assert_eq!(
            bernstein_vazirani(0, 0),
            Err(AlgoError::InvalidRegisterSize { n: 0 })
        );
        assert_eq!(
            bernstein_vazirani(64, 0),
            Err(AlgoError::InvalidRegisterSize { n: 64 })
        );
    }
}
