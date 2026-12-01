//! QAOA for weighted MaxCut, following Qiskit's `QAOAAnsatz` convention.
//!
//! Cut value: `C(z) = Σ_(i,j,w) w · [z_i ≠ z_j] = Σ w/2 · (I − Z_i Z_j)`.
//! The ansatz is `H^⊗n`, then for each layer `l`: `exp(−iγ_l H_C)` with
//! `H_C = Σ (−w/2) Z_i Z_j`, followed by `exp(−iβ_l Σ X_q)`.
//! Parameter layout: index `l` is `γ_l`, index `reps + l` is `β_l`.

use crate::{check_register, AlgoError};
use qcore_ir::{Angle, Circuit, Observable, PauliString};

/// One weighted, undirected edge `(i, j, w)`.
pub type Edge = (usize, usize, f64);

fn check_edges(n: usize, edges: &[Edge]) -> Result<(), AlgoError> {
    if edges.is_empty() {
        return Err(AlgoError::NoEdges);
    }
    for &(i, j, w) in edges {
        if i >= n || j >= n || i == j {
            return Err(AlgoError::InvalidEdge { i, j });
        }
        if !w.is_finite() {
            return Err(AlgoError::NonFiniteWeight);
        }
    }
    Ok(())
}

/// Label with `Z` on qubits `i` and `j` (qubit 0 rightmost).
fn zz_label(n: usize, i: usize, j: usize) -> String {
    (0..n)
        .rev()
        .map(|q| if q == i || q == j { 'Z' } else { 'I' })
        .collect()
}

/// The cut-value observable `Σ w/2 · (I − Z_i Z_j)`; its expectation is the expected cut.
pub fn maxcut_observable(n: usize, edges: &[Edge]) -> Result<Observable, AlgoError> {
    check_register(n)?;
    check_edges(n, edges)?;
    let constant: f64 = edges.iter().map(|&(_, _, w)| w / 2.0).sum();
    let mut terms = vec![(constant, PauliString::identity(n)?)];
    for &(i, j, w) in edges {
        terms.push((-w / 2.0, PauliString::from_label(&zz_label(n, i, j))?));
    }
    Ok(Observable::from_terms(terms)?)
}

/// Cut value of the bitstring `z` (bit `q` is qubit `q`).
pub fn cut_value(z: u64, edges: &[Edge]) -> f64 {
    edges
        .iter()
        .filter(|&&(i, j, _)| (z >> i & 1) != (z >> j & 1))
        .map(|&(_, _, w)| w)
        .sum()
}

/// QAOA MaxCut ansatz with `reps` layers and `2 · reps` parameters (γ's, then β's).
pub fn qaoa_maxcut(n: usize, edges: &[Edge], reps: usize) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    check_edges(n, edges)?;
    if reps == 0 {
        return Err(AlgoError::ZeroReps);
    }
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.h(q)?;
    }
    for layer in 0..reps {
        // exp(−iγ(−w/2) ZZ) = RZZ(−γw).
        for &(i, j, w) in edges {
            c.rzz(Angle::param(layer).scaled(-w), i, j)?;
        }
        // exp(−iβ X) = RX(2β).
        for q in 0..n {
            c.rx(Angle::param(reps + layer).scaled(2.0), q)?;
        }
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_sim::StateVector;

    const SQUARE: &[Edge] = &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];

    fn expected_cut(c: &Circuit, n: usize, edges: &[Edge]) -> f64 {
        StateVector::from_circuit(c)
            .unwrap()
            .expectation(&maxcut_observable(n, edges).unwrap())
            .unwrap()
    }

    #[test]
    fn observable_matches_cut_value_on_every_basis_state() {
        let edges = [(0, 1, 1.5), (1, 2, 0.5), (0, 2, 2.0)];
        for z in 0..8u64 {
            let mut c = Circuit::new(3, 0);
            for q in (0..3).filter(|q| z >> q & 1 == 1) {
                c.x(q).unwrap();
            }
            let got = expected_cut(&c, 3, &edges);
            assert!((got - cut_value(z, &edges)).abs() < 1e-12, "z={z:03b}");
        }
    }

    #[test]
    fn zero_angles_give_the_uniform_average_cut() {
        // γ = β = 0 leaves |+⟩^n: every edge is cut with probability 1/2.
        let c = qaoa_maxcut(4, SQUARE, 2).unwrap();
        assert_eq!(c.num_params(), 4);
        let bound = c.bind(&[0.0; 4]).unwrap();
        assert!((expected_cut(&bound, 4, SQUARE) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn one_layer_improves_on_random_guessing() {
        // Coarse grid search over (γ, β) for p = 1 on the 4-cycle (max cut 4).
        let c = qaoa_maxcut(4, SQUARE, 1).unwrap();
        let mut best = 0.0f64;
        for gi in 0..=20 {
            for bi in 0..=20 {
                let gamma = std::f64::consts::PI * gi as f64 / 20.0;
                let beta = std::f64::consts::FRAC_PI_2 * bi as f64 / 20.0;
                let bound = c.bind(&[gamma, beta]).unwrap();
                best = best.max(expected_cut(&bound, 4, SQUARE));
            }
        }
        // Known p = 1 optimum on a ring is 3/4 of the edges, i.e. 3.0 here.
        assert!(best > 2.9 && best <= 3.0 + 1e-9, "best = {best}");
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert_eq!(qaoa_maxcut(3, &[], 1), Err(AlgoError::NoEdges));
        assert_eq!(
            qaoa_maxcut(3, &[(0, 3, 1.0)], 1),
            Err(AlgoError::InvalidEdge { i: 0, j: 3 })
        );
        assert_eq!(
            qaoa_maxcut(3, &[(1, 1, 1.0)], 1),
            Err(AlgoError::InvalidEdge { i: 1, j: 1 })
        );
        assert_eq!(
            qaoa_maxcut(3, &[(0, 1, f64::NAN)], 1),
            Err(AlgoError::NonFiniteWeight)
        );
        assert_eq!(qaoa_maxcut(3, &[(0, 1, 1.0)], 0), Err(AlgoError::ZeroReps));
    }
}
