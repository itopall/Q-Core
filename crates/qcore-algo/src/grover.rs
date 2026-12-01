//! Grover search over `n` qubits for a set of marked basis states.

use crate::error::check_mask;
use crate::{check_register, AlgoError};
use qcore_ir::{Circuit, IrError};
use std::f64::consts::PI;

/// Rotation angle `θ` with `sin θ = sqrt(M / N)`.
fn theta(n: usize, num_marked: usize) -> f64 {
    (num_marked as f64 / (1u64 << n) as f64).sqrt().asin()
}

/// Iteration count that maximises the success probability: `round(π / 4θ − 1/2)`.
pub fn grover_optimal_iterations(n: usize, num_marked: usize) -> usize {
    (PI / (4.0 * theta(n, num_marked)) - 0.5).round().max(0.0) as usize
}

/// Probability of measuring a marked state after `iterations` rounds: `sin²((2k+1)θ)`.
pub fn grover_success_probability(n: usize, num_marked: usize, iterations: usize) -> f64 {
    ((2 * iterations + 1) as f64 * theta(n, num_marked))
        .sin()
        .powi(2)
}

/// Flips the X gates so that `state` maps to |1…1⟩ (applied before and after an MCZ).
fn flip_zeros(c: &mut Circuit, n: usize, state: u64) -> Result<(), IrError> {
    for q in (0..n).filter(|q| state >> q & 1 == 0) {
        c.x(q)?;
    }
    Ok(())
}

/// Grover search: uniform superposition, then `iterations` rounds of oracle + diffuser.
///
/// `iterations = None` uses [`grover_optimal_iterations`]. The circuit has `n` classical bits.
pub fn grover(n: usize, marked: &[u64], iterations: Option<usize>) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    if marked.is_empty() {
        return Err(AlgoError::NoMarkedStates);
    }
    let mut sorted = marked.to_vec();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            return Err(AlgoError::DuplicateMarkedState { state: pair[0] });
        }
    }
    for &m in &sorted {
        check_mask(m, n)?;
    }

    let all: Vec<_> = (0..n).collect();
    let rounds = iterations.unwrap_or_else(|| grover_optimal_iterations(n, sorted.len()));
    let mut c = Circuit::new(n, n);
    for &q in &all {
        c.h(q)?;
    }
    for _ in 0..rounds {
        // Oracle: −1 phase on every marked state.
        for &m in &sorted {
            flip_zeros(&mut c, n, m)?;
            c.mcz(&all)?;
            flip_zeros(&mut c, n, m)?;
        }
        // Diffuser: reflection about the uniform superposition (up to global phase −1).
        for &q in &all {
            c.h(q)?;
            c.x(q)?;
        }
        c.mcz(&all)?;
        for &q in &all {
            c.x(q)?;
            c.h(q)?;
        }
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_sim::StateVector;

    fn marked_probability(c: &Circuit, marked: &[u64]) -> f64 {
        let p = StateVector::from_circuit(c).unwrap().probabilities();
        marked.iter().map(|&m| p[m as usize]).sum()
    }

    #[test]
    fn success_probability_matches_formula_for_every_iteration_count() {
        for (n, marked) in [
            (2, vec![3u64]),
            (3, vec![5]),
            (4, vec![3, 12]),
            (5, vec![1, 7, 30]),
        ] {
            for k in 0..=4 {
                let c = grover(n, &marked, Some(k)).unwrap();
                let got = marked_probability(&c, &marked);
                let want = grover_success_probability(n, marked.len(), k);
                assert!(
                    (got - want).abs() < 1e-10,
                    "n={n} k={k} got={got} want={want}"
                );
            }
        }
    }

    #[test]
    fn optimal_iterations_find_the_marked_state() {
        let c = grover(6, &[42], None).unwrap();
        assert_eq!(grover_optimal_iterations(6, 1), 6);
        assert!(marked_probability(&c, &[42]) > 0.99);
    }

    #[test]
    fn two_qubits_one_marked_is_exact_after_one_round() {
        let c = grover(2, &[2], None).unwrap();
        assert!((marked_probability(&c, &[2]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert_eq!(grover(3, &[], None), Err(AlgoError::NoMarkedStates));
        assert_eq!(
            grover(3, &[1, 1], None),
            Err(AlgoError::DuplicateMarkedState { state: 1 })
        );
        assert_eq!(
            grover(3, &[8], None),
            Err(AlgoError::MaskOutOfRange { mask: 8, n: 3 })
        );
    }
}
