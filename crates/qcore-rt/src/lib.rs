//! Runtime: batch execution with seeded shots, shot-based expectation estimates, and
//! interactive [`Session`]s.

mod estimate;
mod session;

pub use estimate::{estimate, estimate_on, estimate_with_noise, Estimate, EstimateError};
pub use session::Session;

use qcore_ir::{Circuit, Observable};
use qcore_sim::{
    Backend, MpsBackend, NoiseModel, SeededRng, SimError, StateVector, StateVectorBackend,
    TruncationReport,
};
use std::collections::BTreeMap;

/// Histogram of classical-register outcomes.
///
/// Keys are bitstrings written Qiskit-style: clbit `n-1` first, clbit 0 last.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    map: BTreeMap<String, usize>,
    shots: usize,
}

impl Counts {
    /// Times `bitstring` was observed (0 if never).
    pub fn get(&self, bitstring: &str) -> usize {
        self.map.get(bitstring).copied().unwrap_or(0)
    }

    pub fn shots(&self) -> usize {
        self.shots
    }

    /// Outcomes in lexicographic order of their bitstrings.
    pub fn iter(&self) -> impl Iterator<Item = (&str, usize)> {
        self.map.iter().map(|(k, &v)| (k.as_str(), v))
    }

    /// Number of distinct outcomes.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn record(&mut self, clbits: &[bool]) {
        let key: String = clbits
            .iter()
            .rev()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        *self.map.entry(key).or_insert(0) += 1;
        self.shots += 1;
    }
}

/// Runs `circuit` for `shots` shots on the default state-vector backend.
///
/// The same `seed` always yields the same counts (for a given Q-Core version). A
/// circuit whose measurements are all at the end is simulated once and sampled.
pub fn run(circuit: &Circuit, shots: usize, seed: u64) -> Result<Counts, SimError> {
    run_on(&StateVectorBackend::default(), circuit, shots, seed)
}

/// Runs `circuit` for `shots` noisy shots on the default state-vector backend (quantum
/// trajectories: each shot samples its gate and readout errors from the seeded stream).
pub fn run_with_noise(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    noise: &NoiseModel,
) -> Result<Counts, SimError> {
    run_on(
        &StateVectorBackend::default().with_noise(noise.clone()),
        circuit,
        shots,
        seed,
    )
}

/// Runs `circuit` for `shots` shots on `backend`, drawing randomness from one seeded stream.
pub fn run_on(
    backend: &dyn Backend,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Counts, SimError> {
    let mut rng = SeededRng::new(seed);
    let mut counts = Counts::default();
    backend.run_shots(circuit, shots, &mut rng, &mut |clbits| {
        counts.record(clbits)
    })?;
    Ok(counts)
}

/// Runs `circuit` for `shots` shots on the matrix-product-state `backend`, drawing
/// randomness from one seeded stream, and returns the counts with how much truncation
/// the run needed (the worst shot).
pub fn run_mps(
    backend: &MpsBackend,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<(Counts, TruncationReport), SimError> {
    let mut rng = SeededRng::new(seed);
    let mut counts = Counts::default();
    let report = backend.run_shots_with_report(circuit, shots, &mut rng, &mut |clbits| {
        counts.record(clbits)
    })?;
    Ok((counts, report))
}

/// Exact `⟨ψ|O|ψ⟩` for the final state of a bound circuit without measurements.
pub fn expectation(circuit: &Circuit, observable: &Observable) -> Result<f64, SimError> {
    StateVector::from_circuit(circuit)?.expectation(observable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_algo::{bell, ghz};

    fn measured(mut c: Circuit) -> Circuit {
        c.measure_all().unwrap();
        c
    }

    #[test]
    fn deterministic_circuit_gives_one_outcome() {
        let mut c = Circuit::new(3, 3);
        c.x(0).unwrap().x(2).unwrap().measure_all().unwrap();
        let counts = run(&c, 100, 0).unwrap();
        assert_eq!(counts.get("101"), 100);
        assert_eq!(counts.len(), 1);
    }

    #[test]
    fn bitstring_order_is_highest_clbit_first() {
        let mut c = Circuit::new(2, 2);
        c.x(0).unwrap().measure_all().unwrap();
        assert_eq!(run(&c, 1, 0).unwrap().get("01"), 1);
    }

    #[test]
    fn bell_counts_are_correlated_and_balanced() {
        let shots = 10_000;
        let counts = run(&measured(bell()), shots, 42).unwrap();
        assert_eq!(counts.get("00") + counts.get("11"), shots);
        let frac = counts.get("00") as f64 / shots as f64;
        // 5 sigma for p = 0.5 at 10 000 shots is 0.025.
        assert!((frac - 0.5).abs() < 0.025, "fraction of 00 = {frac}");
    }

    #[test]
    fn ghz_counts_only_all_zero_or_all_one() {
        let counts = run(&measured(ghz(5).unwrap()), 2_000, 7).unwrap();
        assert_eq!(counts.get("00000") + counts.get("11111"), 2_000);
    }

    #[test]
    fn same_seed_same_counts_different_seed_differs() {
        let c = measured(ghz(4).unwrap());
        assert_eq!(run(&c, 500, 11).unwrap(), run(&c, 500, 11).unwrap());
        assert_ne!(run(&c, 500, 11).unwrap(), run(&c, 500, 12).unwrap());
    }

    #[test]
    fn zero_shots_gives_empty_counts() {
        let counts = run(&measured(bell()), 0, 0).unwrap();
        assert!(counts.is_empty());
        assert_eq!(counts.shots(), 0);
    }

    #[test]
    fn expectation_of_bell_state() {
        let zz = Observable::from_labels(&[("ZZ", 2.0), ("II", -1.0)]).unwrap();
        assert!((expectation(&bell(), &zz).unwrap() - 1.0).abs() < 1e-12);
        assert!(matches!(
            expectation(&measured(bell()), &zz),
            Err(SimError::NonUnitaryCircuit)
        ));
    }

    #[test]
    fn mps_runs_report_truncation_and_match_run_on() {
        let c = measured(ghz(60).unwrap());
        let backend = MpsBackend::default();
        let (counts, report) = run_mps(&backend, &c, 300, 5).unwrap();
        assert_eq!(
            counts.get(&"0".repeat(60)) + counts.get(&"1".repeat(60)),
            300
        );
        assert_eq!((report.truncations, report.max_bond), (0, 2));
        assert_eq!(counts, run_on(&backend, &c, 300, 5).unwrap());
    }

    #[test]
    fn backend_errors_propagate() {
        let backend = StateVectorBackend::with_max_qubits(1);
        assert!(matches!(
            run_on(&backend, &measured(bell()), 10, 0),
            Err(SimError::TooManyQubits { .. })
        ));
    }
}
