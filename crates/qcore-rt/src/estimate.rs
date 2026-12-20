//! Shot-based expectation values: measure a Pauli observable as hardware would.
//!
//! The observable's terms are split into qubit-wise commuting groups (greedy: each term
//! joins the first group whose letters agree with it on every qubit both act on; terms
//! are taken in term order, or by decreasing `|c|` with [`Grouping::LargestFirst`]).
//! Each group runs as one circuit: the input circuit, a basis change on every qubit the
//! group acts on (`X`: `h`; `Y`: `sdg`, `h`; `Z`: nothing), and a measurement of those
//! qubits. A shot's value is `Σ c_k (−1)^{parity_k}` over the group's terms; the group's
//! estimate is the mean over its shots, and its variance the sample variance divided by
//! the shot count. Groups are independent, so their means and variances add. Identity
//! terms are added exactly.
//!
//! [`Allocation`] decides how many shots each group gets: the same `shots` each (the
//! default), or a total of `shots` split in proportion to `Σ |c_k|` or to each group's
//! standard deviation estimated from a pilot round. The estimator's variance at a total
//! of `N` shots is `Σ σ_g² / n_g`, smallest for `n_g ∝ σ_g`
//! (`docs/benchmarks/estimator-allocation.md`).
//!
//! Basis-change gates are ordinary gates: under a [`NoiseModel`] they get its gate
//! errors, and every measured bit gets its readout error, so the estimate carries the
//! bias a noisy device would show.

use qcore_ir::{Circuit, Gate, Observable, Op, PauliString};
use qcore_sim::{Backend, NoiseModel, SeededRng, SimError, StateVectorBackend};
use std::collections::BTreeMap;
use std::fmt;

/// A shot-based estimate of `⟨O⟩`.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    /// The estimated expectation value.
    pub value: f64,
    /// Its standard error: `sqrt(Σ_groups sample_variance_g / shots_g)`.
    pub std_error: f64,
    /// Number of measured circuits (qubit-wise commuting groups); 0 when every term is
    /// the identity.
    pub groups: usize,
    /// The `shots` argument: shots per group under [`Allocation::Equal`], the total
    /// otherwise.
    pub shots: usize,
    /// The shots each group ran, in group order (pilot shots included).
    pub group_shots: Vec<usize>,
}

/// How the shots are shared among the measured groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Allocation {
    /// Every group runs `shots` shots (the default; `shots × groups` in total).
    #[default]
    Equal,
    /// `shots` in total, split in proportion to each group's `Σ |c_k|` (an upper bound
    /// on its standard deviation), at least 2 per group. Needs no pilot, but near an
    /// eigenstate it can do worse than [`Allocation::Equal`].
    Weighted,
    /// `shots` in total. A pilot round gives every group `p = max(2, shots / (10·groups))`
    /// shots; the rest is split in proportion to each group's standard deviation from
    /// the pilot, `sqrt((Σ (x − x̄)² + (Σ |c_k|)²) / p)`: the sample's sum of squares plus
    /// one pseudo-shot at the bound, so a group whose few pilot shots all agreed still
    /// gets a share. A group's mean and variance pool its pilot and main shots.
    Variance,
    /// `shots` in total, each measuring one term drawn with probability `|c_k| / M`,
    /// `M = Σ_k |c_k|` over the non-identity terms (Rosalin's weighted random sampling,
    /// `docs/shot-aware-optimization.md` D4). The draws come first, one
    /// [`SeededRng::next_u64`] per shot from the seed's stream, its top 53 bits mapped to
    /// `[0, 1)` and then by cumulative probability in term order; each drawn term then
    /// runs its count of shots in its own circuit, in term order. A shot of term `k` with
    /// outcome `b = ±1` contributes `M · sign(c_k) · b`; the estimate is the identity
    /// terms' constant plus the mean contribution (unbiased, per-shot variance
    /// `M² − (⟨O⟩ − c_I)²`), and its standard error the contributions' sample standard
    /// deviation over `√shots`. [`Estimate::groups`] counts the drawn terms and
    /// [`Estimate::group_shots`] gives their shots in term order. The [`Grouping`] is
    /// ignored: every draw measures one term.
    Sampled,
}

/// The order in which terms are offered to the greedy qubit-wise grouping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Grouping {
    /// Term order (the default).
    #[default]
    TermOrder,
    /// Decreasing `|c|` (stable for equal magnitudes), so the large terms share groups.
    LargestFirst,
}

/// Options of [`estimate_with_options`]; the default is the plain [`estimate_on`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EstimateOptions {
    pub allocation: Allocation,
    pub grouping: Grouping,
}

/// Why an estimate could not be made.
#[derive(Clone, Debug, PartialEq)]
pub enum EstimateError {
    /// A standard error needs at least two shots per group (`groups` of them).
    TooFewShots { shots: usize, groups: usize },
    /// The circuit or a backend rejected the run.
    Sim(SimError),
    /// A cost built by [`crate::shot_cost`] was asked for a metric or Hessian, which it
    /// cannot estimate from shots (`docs/shot-aware-optimization.md` D4).
    UnsupportedRequest,
}

impl fmt::Display for EstimateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EstimateError::TooFewShots { shots, groups } => write!(
                f,
                "{shots} shots requested for {groups} groups; an estimate needs at least 2 \
                 per group"
            ),
            EstimateError::Sim(e) => e.fmt(f),
            EstimateError::UnsupportedRequest => write!(
                f,
                "this cost cannot give the requested metric or Hessian from shots"
            ),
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
    estimate_with_options(
        backend,
        circuit,
        observable,
        shots,
        seed,
        EstimateOptions::default(),
    )
}

/// As [`estimate_on`], with a shot [`Allocation`] and a term [`Grouping`]. The default
/// options give exactly [`estimate_on`]'s results. Under [`Allocation::Equal`] `shots`
/// is per group; otherwise it is the total, at least 2 per group. Every round draws
/// from one seeded stream in group order (the pilot round of [`Allocation::Variance`]
/// first), so the same seed and options give the same estimate.
pub fn estimate_with_options(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    shots: usize,
    seed: u64,
    options: EstimateOptions,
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
    if options.allocation == Allocation::Sampled {
        return estimate_sampled(backend, circuit, observable, shots, seed);
    }
    let (constant, groups) = qubit_wise_groups(observable, options.grouping);
    let g = groups.len();
    let too_few = EstimateError::TooFewShots { shots, groups: g };
    if shots < 2 {
        return Err(too_few);
    }
    let circuits: Vec<Circuit> = groups.iter().map(|gr| gr.circuit(circuit)).collect();
    let mut outcomes: Vec<BTreeMap<u64, usize>> = vec![BTreeMap::new(); g];
    let mut group_shots = vec![0usize; g];
    let mut rng = SeededRng::new(seed);
    let mut round = |plan: &[usize],
                     outcomes: &mut [BTreeMap<u64, usize>],
                     group_shots: &mut [usize]|
     -> Result<(), EstimateError> {
        for (i, &n) in plan.iter().enumerate() {
            if n > 0 {
                sample(backend, &circuits[i], n, &mut rng, &mut outcomes[i])?;
                group_shots[i] += n;
            }
        }
        Ok(())
    };
    match options.allocation {
        Allocation::Equal => round(&vec![shots; g], &mut outcomes, &mut group_shots)?,
        Allocation::Weighted => {
            if shots < 2 * g {
                return Err(too_few);
            }
            let weights: Vec<f64> = groups.iter().map(Group::abs_weight).collect();
            let plan = split(shots, 2, &weights);
            round(&plan, &mut outcomes, &mut group_shots)?;
        }
        Allocation::Variance => {
            if shots < 2 * g {
                return Err(too_few);
            }
            let pilot = (shots / (10 * g.max(1))).max(2);
            round(&vec![pilot; g], &mut outcomes, &mut group_shots)?;
            // One pseudo-shot at the bound keeps a pilot that happened to see one value
            // (likely when few shots meet a skewed group) from starving that group.
            let sigmas: Vec<f64> = groups
                .iter()
                .zip(&outcomes)
                .map(|(gr, o)| {
                    let ss = gr.mean_and_variance(o, pilot).1 * (pilot - 1) as f64;
                    ((ss + gr.abs_weight().powi(2)) / pilot as f64).sqrt()
                })
                .collect();
            let plan = split(shots - pilot * g, 0, &sigmas);
            round(&plan, &mut outcomes, &mut group_shots)?;
        }
        Allocation::Sampled => unreachable!("handled by estimate_sampled above"),
    }
    let (mut value, mut variance) = (constant, 0.0);
    for ((group, o), &n) in groups.iter().zip(&outcomes).zip(&group_shots) {
        let (mean, var) = group.mean_and_variance(o, n);
        value += mean;
        variance += var / n as f64;
    }
    Ok(Estimate {
        value,
        std_error: variance.sqrt(),
        groups: g,
        shots,
        group_shots,
    })
}

/// [`Allocation::Sampled`]: weighted random sampling of terms (Rosalin). The circuit
/// and observable sizes are already checked.
fn estimate_sampled(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    shots: usize,
    seed: u64,
) -> Result<Estimate, EstimateError> {
    let mut constant = 0.0;
    let mut terms: Vec<(f64, Group)> = Vec::new();
    for (c, p) in observable.terms() {
        let support = p.x_mask() | p.z_mask();
        if support == 0 {
            constant += c;
            continue;
        }
        let basis: Vec<(usize, Letter)> = (0..observable.num_qubits())
            .filter_map(|q| letter(p, q).map(|l| (q, l)))
            .collect();
        let mask = (1u64 << basis.len()) - 1;
        terms.push((
            *c,
            Group {
                basis,
                terms: vec![(*c, mask)],
            },
        ));
    }
    if shots < 2 {
        return Err(EstimateError::TooFewShots {
            shots,
            groups: terms.len(),
        });
    }
    let m: f64 = terms.iter().map(|(c, _)| c.abs()).sum();
    if terms.is_empty() || m == 0.0 {
        return Ok(Estimate {
            value: constant,
            std_error: 0.0,
            groups: 0,
            shots,
            group_shots: Vec::new(),
        });
    }
    let mut rng = SeededRng::new(seed);
    let mut counts = vec![0usize; terms.len()];
    for _ in 0..shots {
        let u = (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        let mut cumulative = 0.0;
        // The last term takes any `u` that rounding leaves past the final sum.
        let mut chosen = terms.len() - 1;
        for (k, (c, _)) in terms.iter().enumerate() {
            cumulative += c.abs() / m;
            if u < cumulative {
                chosen = k;
                break;
            }
        }
        counts[chosen] += 1;
    }
    // Sum of contributions; each has square M², so the sum of squares is shots · M².
    let mut sum = 0.0;
    let mut group_shots = Vec::new();
    for ((c, group), &n) in terms.iter().zip(&counts) {
        if n == 0 {
            continue;
        }
        let mut outcomes = BTreeMap::new();
        sample(backend, &group.circuit(circuit), n, &mut rng, &mut outcomes)?;
        let scale = m / c.abs();
        for (&bits, &k) in &outcomes {
            sum += k as f64 * scale * group.value(bits);
        }
        group_shots.push(n);
    }
    let n = shots as f64;
    let mean = sum / n;
    let variance = ((n * m * m - n * mean * mean) / (n - 1.0)).max(0.0);
    Ok(Estimate {
        value: constant + mean,
        std_error: (variance / n).sqrt(),
        groups: group_shots.len(),
        shots,
        group_shots,
    })
}

/// Runs `shots` shots of `measured` and tallies the measured bits (clbit `i` = bit `i`).
fn sample(
    backend: &dyn Backend,
    measured: &Circuit,
    shots: usize,
    rng: &mut SeededRng,
    outcomes: &mut BTreeMap<u64, usize>,
) -> Result<(), SimError> {
    backend.run_shots(measured, shots, rng, &mut |clbits| {
        let bits = clbits
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, &b)| acc | (u64::from(b) << i));
        *outcomes.entry(bits).or_insert(0) += 1;
    })
}

/// Splits `total` into `weights.len()` parts of at least `min`, the rest in proportion
/// to `weights` by largest remainder (ties to the lower index). Evenly when the weights
/// sum to zero or are not finite. Needs `total ≥ min · weights.len()`.
fn split(total: usize, min: usize, weights: &[f64]) -> Vec<usize> {
    let g = weights.len();
    if g == 0 {
        return Vec::new();
    }
    let rest = total - min * g;
    let sum: f64 = weights.iter().sum();
    let even = vec![1.0; g];
    let w = if sum > 0.0 && sum.is_finite() {
        weights
    } else {
        &even[..]
    };
    let sum: f64 = w.iter().sum();
    let ideal: Vec<f64> = w.iter().map(|x| rest as f64 * x / sum).collect();
    // `ideal` sums to `rest` up to rounding; flooring keeps the sum at most `rest`.
    let mut parts: Vec<usize> = ideal.iter().map(|x| x.floor() as usize).collect();
    let assigned: usize = parts.iter().sum();
    let mut order: Vec<usize> = (0..g).collect();
    order.sort_by(|&a, &b| {
        let (fa, fb) = (ideal[a] - ideal[a].floor(), ideal[b] - ideal[b].floor());
        fb.total_cmp(&fa).then(a.cmp(&b))
    });
    for &i in order.iter().cycle().take(rest.saturating_sub(assigned)) {
        parts[i] += 1;
    }
    parts.iter().map(|p| p + min).collect()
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
fn qubit_wise_groups(observable: &Observable, grouping: Grouping) -> (f64, Vec<Group>) {
    let n = observable.num_qubits();
    let mut constant = 0.0;
    // Per group: the letter on each qubit (None = free) and its terms.
    let mut letters: Vec<Vec<Option<Letter>>> = Vec::new();
    let mut members: Vec<Vec<(f64, PauliString)>> = Vec::new();
    let mut terms: Vec<(f64, PauliString)> = observable.terms().to_vec();
    if grouping == Grouping::LargestFirst {
        // Stable: equal magnitudes keep their term order.
        terms.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    }
    for (c, p) in terms {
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
    /// `Σ |c_k|`: the largest a shot's value can be, so a bound on its standard deviation.
    fn abs_weight(&self) -> f64 {
        self.terms.iter().map(|(c, _)| c.abs()).sum()
    }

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
        let (constant, groups) = qubit_wise_groups(&o, Grouping::TermOrder);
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

    fn with(allocation: Allocation, grouping: Grouping) -> EstimateOptions {
        EstimateOptions {
            allocation,
            grouping,
        }
    }

    fn sv() -> StateVectorBackend {
        StateVectorBackend::default()
    }

    #[test]
    fn default_options_keep_the_0_6_0_results() {
        // Bits printed by `qcore_rt::estimate` at v0.6.0 (main at afcc63c).
        let mut c = Circuit::new(3, 0);
        c.ry(0.7, 0).unwrap().rz(0.4, 0).unwrap();
        c.rx(1.1, 1).unwrap().cx(0, 1).unwrap().ry(-0.3, 1).unwrap();
        c.cx(1, 2).unwrap().ry(0.9, 2).unwrap();
        let o = obs(&[
            ("ZIZ", 0.8),
            ("IXI", -0.6),
            ("YZI", 1.3),
            ("XYX", 0.4),
            ("III", 0.25),
            ("ZZI", -0.2),
            ("IYY", 0.05),
        ]);
        let pinned = [
            (0, 0x3fd65c91d14e3bcf_u64, 0x3fb2e20aa8d6c40b_u64),
            (7, 0x3fd264c2f837b4a2, 0x3fb2d9dec71d7467),
            (123, 0x3fd027525460aa64, 0x3fb2e328988c72c5),
        ];
        for (seed, value, std_error) in pinned {
            let e = estimate(&c, &o, 500, seed).unwrap();
            assert_eq!(
                (e.value.to_bits(), e.std_error.to_bits()),
                (value, std_error)
            );
            assert_eq!(e.group_shots, vec![500; 5]);
            let d = estimate_with_options(&sv(), &c, &o, 500, seed, EstimateOptions::default());
            assert_eq!(d.unwrap(), e);
        }
    }

    #[test]
    fn split_keeps_the_total_and_the_minimum() {
        assert_eq!(split(10, 2, &[1.0, 1.0, 2.0]), vec![3, 3, 4]);
        assert_eq!(split(100, 2, &[3.0, 1.0]), vec![74, 26]);
        // Largest remainder: 7 · (1/3, 1/3, 1/3) = 2.33 each, the spare shot to group 0.
        assert_eq!(split(7, 0, &[1.0, 1.0, 1.0]), vec![3, 2, 2]);
        assert_eq!(split(9, 2, &[0.0, 0.0]), vec![5, 4]);
        assert_eq!(split(4, 2, &[5.0, 0.0]), vec![2, 2]);
        assert_eq!(split(6, 0, &[f64::NAN, 1.0]), vec![3, 3]);
        assert_eq!(split(5, 0, &[]), Vec::<usize>::new());
        for total in 6..60 {
            let parts = split(total, 2, &[0.3, 1.7, 0.01]);
            assert_eq!(parts.iter().sum::<usize>(), total);
            assert!(parts.iter().all(|&p| p >= 2));
        }
    }

    #[test]
    fn largest_first_groups_the_large_terms_together() {
        // Term order: ZZ, then XI joins nothing (X vs Z on qubit 1) … three groups. By
        // |c|: XX and XI share a group, ZZ and IZ another.
        let o = obs(&[("ZZ", 0.1), ("XI", 1.0), ("IZ", 0.5), ("XX", 2.0)]);
        let (_, groups) = qubit_wise_groups(&o, Grouping::TermOrder);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].terms, vec![(0.1, 0b11), (0.5, 0b01)]);
        let (_, groups) = qubit_wise_groups(&o, Grouping::LargestFirst);
        assert_eq!(groups[0].basis, vec![(0, Letter::X), (1, Letter::X)]);
        assert_eq!(groups[0].terms, vec![(2.0, 0b11), (1.0, 0b10)]);
        assert_eq!(groups[1].terms, vec![(0.5, 0b01), (0.1, 0b11)]);
        // Equal magnitudes keep term order.
        let o = obs(&[("ZI", -1.0), ("XI", 1.0), ("IZ", 1.0)]);
        let (_, groups) = qubit_wise_groups(&o, Grouping::LargestFirst);
        assert_eq!(groups[0].terms, vec![(-1.0, 0b10), (1.0, 0b01)]);
    }

    #[test]
    fn budgets_are_totals_split_by_weight_or_pilot_spread() {
        // Bell state: ZZ and XX deterministic, YI a fair ±0.5.
        let o = obs(&[("ZZ", 1.0), ("XX", 3.0), ("YI", 0.5)]);
        let w = with(Allocation::Weighted, Grouping::TermOrder);
        let e = estimate_with_options(&sv(), &bell(), &o, 902, 1, w).unwrap();
        // 896 spare shots ∝ (1, 3, 0.5) = 199.1, 597.3, 99.6 → 199 + 1, 597, 100.
        assert_eq!(e.group_shots, vec![201, 599, 102]);
        assert_eq!((e.shots, e.groups), (902, 3));
        let v = with(Allocation::Variance, Grouping::TermOrder);
        let e = estimate_with_options(&sv(), &bell(), &o, 1000, 1, v).unwrap();
        // Pilot: 1000 / 30 = 33 shots each. The deterministic groups keep only their
        // pseudo-shot, σ = |c| / sqrt(33) = 0.17 and 0.52; YI's pilot spread is about
        // 0.5. The other 901 shots split about 0.17 : 0.52 : 0.5.
        assert_eq!(e.group_shots, vec![165, 430, 405]);
        assert_eq!(e.shots, 1000);
        assert!((e.value - 4.0).abs() < 5.0 * e.std_error, "{e:?}");
        // Every pilot constant: the rest splits as Σ |c|, 90 ∝ (1, 3) = 22.5, 67.5.
        let o = obs(&[("ZZ", 1.0), ("XX", 3.0)]);
        let e = estimate_with_options(&sv(), &bell(), &o, 100, 1, v).unwrap();
        assert_eq!(
            (e.group_shots, e.value, e.std_error),
            (vec![28, 72], 4.0, 0.0)
        );
    }

    #[test]
    fn every_option_is_within_five_sigma_and_reproducible() {
        let o = obs(&[
            ("ZI", 0.8),
            ("IX", -0.6),
            ("YZ", 1.3),
            ("XY", 0.04),
            ("ZZ", 0.1),
            ("II", 0.25),
        ]);
        let c = tilted();
        let exact = expectation(&c, &o).unwrap();
        for allocation in [
            Allocation::Equal,
            Allocation::Weighted,
            Allocation::Variance,
        ] {
            for grouping in [Grouping::TermOrder, Grouping::LargestFirst] {
                let opt = with(allocation, grouping);
                for seed in 0..10 {
                    let e = estimate_with_options(&sv(), &c, &o, 4000, seed, opt).unwrap();
                    let z = (e.value - exact) / e.std_error;
                    assert!(z.abs() < 5.0, "{opt:?} seed {seed}: z = {z}");
                    let total: usize = e.group_shots.iter().sum();
                    let expected = match allocation {
                        Allocation::Equal => 4000 * e.groups,
                        _ => 4000,
                    };
                    assert_eq!(total, expected, "{opt:?}");
                    let again = estimate_with_options(&sv(), &c, &o, 4000, seed, opt);
                    assert_eq!(again.unwrap(), e);
                }
            }
        }
    }

    #[test]
    fn allocation_lowers_the_spread_at_the_same_total() {
        // Groups: XX (σ = 1.73), ZI + IY (σ = 0.05), YI (σ = 0.04). The equal split spends
        // two thirds of the shots on the small groups.
        let o = obs(&[("XX", 2.0), ("ZI", 0.05), ("YI", 0.05), ("IY", 0.05)]);
        let c = tilted();
        let spread = |allocation, shots| {
            let opt = with(allocation, Grouping::TermOrder);
            let v: Vec<f64> = (0..300)
                .map(|s| {
                    let e = estimate_with_options(&sv(), &c, &o, shots, s, opt).unwrap();
                    e.value
                })
                .collect();
            let m = v.iter().sum::<f64>() / v.len() as f64;
            v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64
        };
        let equal = spread(Allocation::Equal, 100);
        let weighted = spread(Allocation::Weighted, 300);
        let variance = spread(Allocation::Variance, 300);
        // Analytic N·Var (tools/estimator_allocation.py): equal 9.00, weighted 3.33,
        // optimal 3.31, so a ratio of 0.37; the sample variance of 300 runs is known to
        // about 8 %.
        assert!(
            weighted < 0.6 * equal,
            "weighted {weighted} vs equal {equal}"
        );
        assert!(
            variance < 0.6 * equal,
            "variance {variance} vs equal {equal}"
        );
    }

    #[test]
    fn budgets_need_two_shots_per_group() {
        let o = obs(&[("ZZ", 1.0), ("XX", 1.0), ("YI", 1.0)]);
        for allocation in [Allocation::Weighted, Allocation::Variance] {
            let opt = with(allocation, Grouping::TermOrder);
            assert_eq!(
                estimate_with_options(&sv(), &bell(), &o, 5, 0, opt),
                Err(EstimateError::TooFewShots {
                    shots: 5,
                    groups: 3
                })
            );
            let e = estimate_with_options(&sv(), &bell(), &o, 6, 0, opt).unwrap();
            assert_eq!(e.group_shots, vec![2, 2, 2]);
            let e = estimate_with_options(&sv(), &bell(), &obs(&[("II", 2.0)]), 2, 0, opt);
            assert_eq!(e.unwrap().value, 2.0);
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
            Err(EstimateError::TooFewShots {
                shots: 1,
                groups: 1
            })
        );
        let mut p = Circuit::new(1, 0);
        p.rx(qcore_ir::Angle::param(0), 0).unwrap();
        assert_eq!(
            estimate(&p, &obs(&[("Z", 1.0)]), 10, 0),
            Err(EstimateError::Sim(SimError::UnboundParameters { count: 1 }))
        );
    }
}
