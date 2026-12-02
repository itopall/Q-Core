//! Shot-based expectation values: measure a Pauli observable as hardware would.
//!
//! The observable's terms are split into qubit-wise commuting groups (greedy, in term
//! order: each term joins the first group whose letters agree with it on every qubit
//! both act on). Each group runs as one circuit: the input circuit, a basis change on
//! every qubit the group acts on (`X`: `h`; `Y`: `sdg`, `h`; `Z`: nothing), and a
//! measurement of those qubits. A shot's value is `Σ c_k (−1)^{parity_k}` over the
//! group's terms; the group's estimate is the mean over its shots, and its variance the
//! sample variance divided by the shot count. Groups are independent, so their means
//! and variances add. Identity terms are added exactly.
//!
//! Basis-change gates are ordinary gates: under a [`NoiseModel`] they get its gate
//! errors, and every measured bit gets its readout error, so the estimate carries the
//! bias a noisy device would show.

use qcore_ir::{Circuit, Gate, Observable, Op, PauliString};
use qcore_sim::{Backend, NoiseModel, SeededRng, SimError, StateVectorBackend};
use std::collections::BTreeMap;
use std::fmt;

/// A shot-based estimate of `⟨O⟩`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// The estimated expectation value.
    pub value: f64,
    /// Its standard error: `sqrt(Σ_groups sample_variance / shots)`.
    pub std_error: f64,
    /// Number of measured circuits (qubit-wise commuting groups); 0 when every term is
    /// the identity.
    pub groups: usize,
    /// Shots per group.
    pub shots: usize,
}

/// Why an estimate could not be made.
#[derive(Clone, Debug, PartialEq)]
pub enum EstimateError {
    /// A standard error needs at least two shots per group.
    TooFewShots { shots: usize },
    /// The circuit or a backend rejected the run.
    Sim(SimError),
}

impl fmt::Display for EstimateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EstimateError::TooFewShots { shots } => write!(
                f,
                "{shots} shots requested; an estimate needs at least 2 per group"
            ),
            EstimateError::Sim(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for EstimateError {}

impl From<SimError> for EstimateError {
    fn from(e: SimError) -> Self {
        EstimateError::Sim(e)
    }
}

/// Estimates `⟨O⟩` on the final state of `circuit` from `shots` shots per qubit-wise
/// commuting group, on the default state-vector backend.
pub fn estimate(
    circuit: &Circuit,
    observable: &Observable,
    shots: usize,
    seed: u64,
) -> Result<Estimate, EstimateError> {
    estimate_on(
        &StateVectorBackend::default(),
        circuit,
        observable,
        shots,
        seed,
    )
}

/// As [`estimate`], with gate and readout errors from `noise` (quantum trajectories).
pub fn estimate_with_noise(
    circuit: &Circuit,
    observable: &Observable,
    shots: usize,
    seed: u64,
    noise: &NoiseModel,
) -> Result<Estimate, EstimateError> {
    estimate_on(
        &StateVectorBackend::default().with_noise(noise.clone()),
        circuit,
        observable,
        shots,
        seed,
    )
}

/// As [`estimate`], on `backend`. All groups draw from one seeded stream, in group
/// order, so the same seed gives the same estimate.
///
/// `circuit` must have no measurement or reset; its classical bits are ignored.
pub fn estimate_on(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    shots: usize,
    seed: u64,
) -> Result<Estimate, EstimateError> {
    if circuit.has_non_unitary() {
        return Err(SimError::NonUnitaryCircuit.into());
    }
    if observable.num_qubits() != circuit.num_qubits() {
        return Err(SimError::ObservableSizeMismatch {
            state: circuit.num_qubits(),
            observable: observable.num_qubits(),
        }
        .into());
    }
    if shots < 2 {
        return Err(EstimateError::TooFewShots { shots });
    }
    let (constant, groups) = qubit_wise_groups(observable);
    let mut rng = SeededRng::new(seed);
    let (mut value, mut variance) = (constant, 0.0);
    for group in &groups {
        let measured = group.circuit(circuit);
        let mut outcomes: BTreeMap<u64, usize> = BTreeMap::new();
        backend.run_shots(&measured, shots, &mut rng, &mut |clbits| {
            let bits = clbits
                .iter()
                .enumerate()
                .fold(0u64, |acc, (i, &b)| acc | (u64::from(b) << i));
            *outcomes.entry(bits).or_insert(0) += 1;
        })?;
        let (mean, var) = group.mean_and_variance(&outcomes, shots);
        value += mean;
        variance += var / shots as f64;
    }
    Ok(Estimate {
        value,
        std_error: variance.sqrt(),
        groups: groups.len(),
        shots,
    })
}

/// Qubit-wise commuting terms measured together.
#[derive(Debug)]
struct Group {
    /// The basis on each measured qubit, ascending by qubit; clbit `i` holds entry `i`.
    basis: Vec<(usize, Letter)>,
    /// Each term's coefficient and the clbits whose parity gives its sign.
    terms: Vec<(f64, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Letter {
    X,
    Y,
    Z,
}

fn letter(p: &PauliString, q: usize) -> Option<Letter> {
    match (p.x_mask() >> q & 1, p.z_mask() >> q & 1) {
        (0, 0) => None,
        (1, 0) => Some(Letter::X),
        (0, 1) => Some(Letter::Z),
        _ => Some(Letter::Y),
    }
}

/// Splits `observable` into its identity part and qubit-wise commuting groups.
fn qubit_wise_groups(observable: &Observable) -> (f64, Vec<Group>) {
    let n = observable.num_qubits();
    let mut constant = 0.0;
    // Per group: the letter on each qubit (None = free) and its terms.
    let mut letters: Vec<Vec<Option<Letter>>> = Vec::new();
    let mut members: Vec<Vec<(f64, PauliString)>> = Vec::new();
    for &(c, p) in observable.terms() {
        if p.x_mask() | p.z_mask() == 0 {
            constant += c;
            continue;
        }
        let fits = |g: &Vec<Option<Letter>>| {
            (0..n).all(|q| match (g[q], letter(&p, q)) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            })
        };
        let index = match letters.iter().position(fits) {
            Some(i) => i,
            None => {
                letters.push(vec![None; n]);
                members.push(Vec::new());
                letters.len() - 1
            }
        };
        for (q, slot) in letters[index].iter_mut().enumerate() {
            if let Some(l) = letter(&p, q) {
                *slot = Some(l);
            }
        }
        members[index].push((c, p));
    }
    let groups = letters
        .into_iter()
        .zip(members)
        .map(|(g, terms)| {
            let basis: Vec<(usize, Letter)> = g
                .iter()
                .enumerate()
                .filter_map(|(q, l)| l.map(|l| (q, l)))
                .collect();
            let terms = terms
                .iter()
                .map(|(c, p)| {
                    let support = p.x_mask() | p.z_mask();
                    let clbits = basis
                        .iter()
                        .enumerate()
                        .filter(|(_, (q, _))| support >> q & 1 == 1)
                        .fold(0u64, |acc, (i, _)| acc | 1 << i);
                    (*c, clbits)
                })
                .collect();
            Group { basis, terms }
        })
        .collect();
    (constant, groups)
}

impl Group {
    /// `circuit`, then this group's basis change and measurement.
    fn circuit(&self, circuit: &Circuit) -> Circuit {
        let mut c = Circuit::new(circuit.num_qubits(), self.basis.len());
        let mut ops: Vec<Op> = circuit.ops().to_vec();
        for &(q, l) in &self.basis {
            match l {
                Letter::X => ops.push(Op::Gate {
                    gate: Gate::H,
                    target: q,
                }),
                Letter::Y => {
                    ops.push(Op::Gate {
                        gate: Gate::Sdg,
                        target: q,
                    });
                    ops.push(Op::Gate {
                        gate: Gate::H,
                        target: q,
                    });
                }
                Letter::Z => {}
            }
        }
        for (clbit, &(qubit, _)) in self.basis.iter().enumerate() {
            ops.push(Op::Measure { qubit, clbit });
        }
        for op in ops {
            // Every op was valid in `circuit` (same qubit count), the basis change acts on
            // qubits of the observable, which has as many qubits as the circuit, and clbit
            // `i` < `basis.len()` = the clbit count.
            c.push(op)
                .expect("ops of a valid circuit and in-range measurements");
        }
        c
    }

    /// One shot's value for the measured bits `bits` (clbit `i` = bit `i`).
    fn value(&self, bits: u64) -> f64 {
        self.terms
            .iter()
            .map(|&(c, mask)| {
                if (bits & mask).count_ones().is_multiple_of(2) {
                    c
                } else {
                    -c
                }
            })
            .sum()
    }

    /// Mean and unbiased sample variance of the shot values.
    fn mean_and_variance(&self, outcomes: &BTreeMap<u64, usize>, shots: usize) -> (f64, f64) {
        let n = shots as f64;
        let mean = outcomes
            .iter()
            .map(|(&bits, &k)| k as f64 * self.value(bits))
            .sum::<f64>()
            / n;
        let ss: f64 = outcomes
            .iter()
            .map(|(&bits, &k)| {
                let d = self.value(bits) - mean;
                k as f64 * d * d
            })
            .sum();
        (mean, ss / (n - 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expectation;
    use qcore_algo::{bell, ghz};
    use qcore_sim::{MpsBackend, PauliChannel, ReadoutError, StabilizerBackend};

    fn obs(terms: &[(&str, f64)]) -> Observable {
        Observable::from_labels(terms).unwrap()
    }

    /// A two-qubit state with nonzero ⟨X⟩, ⟨Y⟩ and ⟨Z⟩ on both qubits.
    fn tilted() -> Circuit {
        let mut c = Circuit::new(2, 0);
        c.ry(0.7, 0).unwrap().rz(0.4, 0).unwrap();
        c.rx(1.1, 1).unwrap().cx(0, 1).unwrap().ry(-0.3, 1).unwrap();
        c
    }

    #[test]
    fn groups_are_qubit_wise_commuting_in_term_order() {
        let o = obs(&[
            ("ZZ", 1.0),
            ("XX", 0.5),
            ("IZ", 0.2),
            ("II", 3.0),
            ("XI", -1.0),
            ("YY", 0.1),
        ]);
        let (constant, groups) = qubit_wise_groups(&o);
        assert_eq!(constant, 3.0);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].basis, vec![(0, Letter::Z), (1, Letter::Z)]);
        assert_eq!(groups[0].terms, vec![(1.0, 0b11), (0.2, 0b01)]);
        assert_eq!(groups[1].basis, vec![(0, Letter::X), (1, Letter::X)]);
        assert_eq!(groups[1].terms, vec![(0.5, 0b11), (-1.0, 0b10)]);
        assert_eq!(groups[2].basis, vec![(0, Letter::Y), (1, Letter::Y)]);
    }

    #[test]
    fn deterministic_outcomes_have_zero_error() {
        // Bell state: ZZ = XX = +1, YY = -1, exactly, on every shot.
        let e = estimate(
            &bell(),
            &obs(&[("ZZ", 1.0), ("XX", 2.0), ("YY", 0.5)]),
            50,
            3,
        )
        .unwrap();
        assert_eq!(e.value, 1.0 + 2.0 - 0.5);
        assert_eq!(e.std_error, 0.0);
        assert_eq!((e.groups, e.shots), (3, 50));
    }

    #[test]
    fn identity_only_needs_no_shots_of_any_group() {
        let e = estimate(&bell(), &obs(&[("II", 1.5)]), 2, 0).unwrap();
        assert_eq!((e.value, e.std_error, e.groups), (1.5, 0.0, 0));
    }

    #[test]
    fn estimate_is_within_five_sigma_of_the_exact_value() {
        let o = obs(&[
            ("ZI", 0.8),
            ("IX", -0.6),
            ("YZ", 1.3),
            ("XY", 0.4),
            ("II", 0.25),
        ]);
        let c = tilted();
        let exact = expectation(&c, &o).unwrap();
        for seed in 0..20 {
            let e = estimate(&c, &o, 4000, seed).unwrap();
            let z = (e.value - exact) / e.std_error;
            assert!(z.abs() < 5.0, "seed {seed}: z = {z}");
        }
    }

    #[test]
    fn reported_error_matches_the_spread_across_seeds() {
        let o = obs(&[("ZI", 0.8), ("IX", -0.6), ("YZ", 1.3)]);
        let c = tilted();
        let runs: Vec<Estimate> = (0..400)
            .map(|s| estimate(&c, &o, 500, s).unwrap())
            .collect();
        let n = runs.len() as f64;
        let mean = runs.iter().map(|e| e.value).sum::<f64>() / n;
        let spread =
            (runs.iter().map(|e| (e.value - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let reported = runs.iter().map(|e| e.std_error).sum::<f64>() / n;
        // The spread of 400 samples is known to about 1/sqrt(2·399) ≈ 3.5 %; allow 5σ.
        assert!(
            (spread / reported - 1.0).abs() < 0.18,
            "spread {spread}, reported {reported}"
        );
        let exact = expectation(&c, &o).unwrap();
        assert!((mean - exact).abs() < 5.0 * spread / n.sqrt());
    }

    #[test]
    fn same_seed_same_estimate() {
        let o = obs(&[("ZX", 1.0), ("YI", 0.5)]);
        let a = estimate(&tilted(), &o, 300, 9).unwrap();
        assert_eq!(a, estimate(&tilted(), &o, 300, 9).unwrap());
        assert_ne!(a, estimate(&tilted(), &o, 300, 10).unwrap());
    }

    #[test]
    fn readout_error_shrinks_z_towards_its_analytic_bias() {
        // |0⟩: ⟨Z⟩_read = 1 − 2·P(read 1 | 0).
        let c = Circuit::new(1, 0);
        let noise = NoiseModel::new().with_readout_error(ReadoutError::new(0.1, 0.0).unwrap());
        let e = estimate_with_noise(&c, &obs(&[("Z", 1.0)]), 20_000, 4, &noise).unwrap();
        assert!(((e.value - 0.8) / e.std_error).abs() < 5.0, "{e:?}");
    }

    #[test]
    fn depolarizing_noise_shrinks_the_bell_correlation() {
        // Qiskit's depolarizing(p) gives each non-identity Pauli p / 4^n, so a Pauli
        // operator survives with factor 1 − p (half the Paulis anticommute with it). ZZ
        // after the cx is Z on qubit 1 before it, untouched by the error after h: 1 − p2.
        // XX after the cx is X on qubit 0 before it, damped by the error after h, and
        // each basis-change h adds one more one-qubit channel: (1 − p)³·(1 − p2). Without
        // noise on the basis change it would be (1 − p)·(1 − p2), about 17σ away.
        let (p, p2) = (0.03, 0.06);
        let noise = NoiseModel::new()
            .with_one_qubit_error(PauliChannel::depolarizing(1, p).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::depolarizing(2, p2).unwrap())
            .unwrap();
        let o = obs(&[("ZZ", 1.0), ("XX", 1.0)]);
        let e = estimate_with_noise(&bell(), &o, 40_000, 2, &noise).unwrap();
        let expected = (1.0 - p2) + (1.0 - p).powi(3) * (1.0 - p2);
        assert!(
            ((e.value - expected) / e.std_error).abs() < 5.0,
            "{e:?} vs {expected}"
        );
    }

    #[test]
    fn runs_on_stabilizer_and_mps_backends() {
        let o = obs(&[("ZZZZ", 1.0), ("XXXX", 1.0), ("IIZZ", 1.0)]);
        let c = ghz(4).unwrap();
        for backend in [
            &StabilizerBackend::default() as &dyn Backend,
            &MpsBackend::default() as &dyn Backend,
        ] {
            let e = estimate_on(backend, &c, &o, 64, 1).unwrap();
            assert_eq!((e.value, e.std_error), (3.0, 0.0), "{}", backend.name());
        }
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let mut m = Circuit::new(2, 2);
        m.h(0).unwrap().measure(0, 0).unwrap();
        let zz = obs(&[("ZZ", 1.0)]);
        assert_eq!(
            estimate(&m, &zz, 10, 0),
            Err(EstimateError::Sim(SimError::NonUnitaryCircuit))
        );
        assert_eq!(
            estimate(&bell(), &obs(&[("Z", 1.0)]), 10, 0),
            Err(EstimateError::Sim(SimError::ObservableSizeMismatch {
                state: 2,
                observable: 1
            }))
        );
        assert_eq!(
            estimate(&bell(), &zz, 1, 0),
            Err(EstimateError::TooFewShots { shots: 1 })
        );
        let mut p = Circuit::new(1, 0);
        p.rx(qcore_ir::Angle::param(0), 0).unwrap();
        assert_eq!(
            estimate(&p, &obs(&[("Z", 1.0)]), 10, 0),
            Err(EstimateError::Sim(SimError::UnboundParameters { count: 1 }))
        );
    }
}
