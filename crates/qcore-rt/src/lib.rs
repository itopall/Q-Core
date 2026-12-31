//! Runtime: batch execution with seeded shots, shot-based expectation estimates,
//! gradients of expectation values, optimizers, and interactive [`Session`]s.

mod cost;
mod estimate;
mod gradient;
mod linalg;
mod metric;
pub mod optimize;
mod session;

pub use cost::{exact_cost, fidelity, fidelity_shots, shot_cost, ShotCost};
pub use estimate::{
    estimate, estimate_on, estimate_with_noise, estimate_with_options, Allocation, Estimate,
    EstimateError, EstimateOptions, Grouping,
};
pub use gradient::{
    gradient, hessian, metric_evaluation, metric_tensor, natural_gradient, parameter_shift,
    parameter_shift_hessian, parameter_shift_per_component, Gradient, Hessian, NaturalGradient,
    ShiftGradient, ShiftHessian,
};
pub use metric::{metric_tensor_approx, metric_tensor_shots, MetricApprox, MetricEstimate};
pub use session::{SaveError, Session};

use qcore_ir::{Circuit, Observable};
pub use qcore_sim::auto::Method;
pub use qcore_sim::{OutcomeAverage, PauliPropagation, PauliPropagationOptions};

use qcore_sim::auto::{self, Plan};
use qcore_sim::{
    Backend, DensityMatrix, MpsBackend, NoiseModel, SeededRng, SimError, SimOptions,
    StabilizerBackend, StateVector, StateVectorBackend, TruncationReport,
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

/// Every shot's classical register, in the order the shots were drawn.
///
/// Shot `s`, clbit `i` is `shot(s)[i]` (clbit order, not reversed as in [`Counts`]
/// keys). [`Memory::counts`] gives the histogram [`run_on`] returns for the same run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Memory {
    num_clbits: usize,
    shots: usize,
    bits: Vec<bool>,
}

impl Memory {
    fn new(num_clbits: usize, shots: usize) -> Self {
        Memory {
            num_clbits,
            shots: 0,
            bits: Vec::with_capacity(num_clbits.saturating_mul(shots)),
        }
    }

    pub fn shots(&self) -> usize {
        self.shots
    }

    pub fn num_clbits(&self) -> usize {
        self.num_clbits
    }

    /// The register of shot `s` (clbit `i` at index `i`), or `None` past the last shot.
    pub fn shot(&self, s: usize) -> Option<&[bool]> {
        (s < self.shots).then(|| &self.bits[s * self.num_clbits..(s + 1) * self.num_clbits])
    }

    /// The registers in shot order.
    pub fn iter(&self) -> impl Iterator<Item = &[bool]> {
        (0..self.shots).map(|s| &self.bits[s * self.num_clbits..(s + 1) * self.num_clbits])
    }

    /// All registers back to back, shot-major: shot `s`, clbit `i` at
    /// `s * num_clbits() + i`.
    pub fn as_slice(&self) -> &[bool] {
        &self.bits
    }

    /// The histogram of the shots, as [`run_on`] returns it.
    pub fn counts(&self) -> Counts {
        let mut counts = Counts::default();
        for clbits in self.iter() {
            counts.record(clbits);
        }
        counts
    }
}

/// Where a run puts each shot's register: a histogram or the full memory.
trait Recorder {
    fn record(&mut self, clbits: &[bool]);
}

impl Recorder for Counts {
    fn record(&mut self, clbits: &[bool]) {
        Counts::record(self, clbits);
    }
}

impl Recorder for Memory {
    fn record(&mut self, clbits: &[bool]) {
        debug_assert_eq!(clbits.len(), self.num_clbits);
        self.bits.extend_from_slice(clbits);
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
    record_on(backend, circuit, shots, seed, Counts::default())
}

/// As [`run_on`], keeping every shot's register in draw order instead of a histogram.
/// The same seed draws the same shots: `run_memory_on(..).counts()` equals `run_on(..)`.
pub fn run_memory_on(
    backend: &dyn Backend,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Memory, SimError> {
    record_on(
        backend,
        circuit,
        shots,
        seed,
        Memory::new(circuit.num_clbits(), shots),
    )
}

fn record_on<R: Recorder>(
    backend: &dyn Backend,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    mut out: R,
) -> Result<R, SimError> {
    let mut rng = SeededRng::new(seed);
    backend.run_shots(circuit, shots, &mut rng, &mut |clbits| out.record(clbits))?;
    Ok(out)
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
    record_mps(backend, circuit, shots, seed, Counts::default())
}

fn record_mps<R: Recorder>(
    backend: &MpsBackend,
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    mut out: R,
) -> Result<(R, TruncationReport), SimError> {
    let mut rng = SeededRng::new(seed);
    let report = backend
        .run_shots_with_report(circuit, shots, &mut rng, &mut |clbits| out.record(clbits))?;
    Ok((out, report))
}

/// The result of [`run_auto`]: the counts and the backend that produced them.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoRun {
    pub counts: Counts,
    /// The backend whose counts these are. Running `circuit` on it explicitly, with its
    /// default options and the same seed and noise, gives the same counts.
    pub method: Method,
    /// The MPS truncation report (as from [`run_mps`]) when `method` is [`Method::Mps`].
    pub report: Option<TruncationReport>,
}

/// The result of [`run_auto_memory`]: as [`AutoRun`], with every shot's register.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoMemory {
    pub memory: Memory,
    /// The backend that drew these shots, as [`AutoRun::method`].
    pub method: Method,
    /// The MPS truncation report when `method` is [`Method::Mps`].
    pub report: Option<TruncationReport>,
}

/// Runs `circuit` on a backend chosen from the circuit and `noise` (opt-in; [`run`]
/// stays on the state vector). The rule, measured in `docs/benchmarks/auto-backend.md`:
///
/// - the stabilizer when every op is Clifford and `noise` has no Kraus channel;
/// - the state vector up to 20 qubits;
/// - up to the default state-vector limit (24 qubits), MPS with its bond dimension
///   capped at `2^(⌊n/2⌋ − 5)`, and the state vector from the same seed if the cap
///   binds. Under gate noise, where both run the circuit once per shot, a cap that
///   first binds after the first shot keeps the shots run so far and the rest run at
///   1.5 × the cap; a bind there, or shots costing on average more than two at the
///   cap (`(χ / cap)³` each), still falls back ([`auto::run_capped_mps`], #127);
/// - above it, MPS with default options.
///
/// The same seed gives the same counts for a given Q-Core version. A later version may
/// choose differently; [`AutoRun::method`] says which backend reproduces the counts.
pub fn run_auto(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    noise: Option<&NoiseModel>,
) -> Result<AutoRun, SimError> {
    record_auto(circuit, shots, seed, noise, Counts::default).map(|(counts, method, report)| {
        AutoRun {
            counts,
            method,
            report,
        }
    })
}

/// As [`run_auto`], keeping every shot's register in draw order: the same backend
/// choice and the same shots, so `memory.counts()` equals [`run_auto`]'s counts.
pub fn run_auto_memory(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    noise: Option<&NoiseModel>,
) -> Result<AutoMemory, SimError> {
    let empty = || Memory::new(circuit.num_clbits(), shots);
    record_auto(circuit, shots, seed, noise, empty).map(|(memory, method, report)| AutoMemory {
        memory,
        method,
        report,
    })
}

type Recorded<R> = (R, Method, Option<TruncationReport>);

fn record_auto<R: Recorder>(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
    noise: Option<&NoiseModel>,
    empty: impl Fn() -> R,
) -> Result<Recorded<R>, SimError> {
    let state_vector = || {
        let backend = StateVectorBackend::default();
        let backend = match noise {
            Some(m) => backend.with_noise(m.clone()),
            None => backend,
        };
        record_on(&backend, circuit, shots, seed, empty())
            .map(|out| (out, Method::StateVector, None))
    };
    match auto::plan(circuit, noise) {
        Plan::Stabilizer => {
            let backend = StabilizerBackend::default();
            let backend = match noise {
                Some(m) => backend.with_noise(m.clone()),
                None => backend,
            };
            record_on(&backend, circuit, shots, seed, empty())
                .map(|out| (out, Method::Stabilizer, None))
        }
        Plan::StateVector => state_vector(),
        Plan::CappedMps { max_bond } => {
            let mut out = empty();
            let mut rng = SeededRng::new(seed);
            match auto::run_capped_mps(circuit, noise, max_bond, shots, &mut rng, &mut |clbits| {
                out.record(clbits)
            })? {
                Some(report) => Ok((out, Method::Mps, Some(report))),
                None => state_vector(),
            }
        }
        Plan::Mps => {
            let backend = match noise {
                Some(m) => MpsBackend::default().with_noise(m.clone()),
                None => MpsBackend::default(),
            };
            record_mps(&backend, circuit, shots, seed, empty())
                .map(|(out, report)| (out, Method::Mps, Some(report)))
        }
    }
}

/// The exact output of a bound circuit with measurements, conditional blocks and
/// optional `noise`, without sampling: every final register value with its probability
/// and the density matrix averaged over all outcomes
/// ([`DensityMatrix::outcome_average`], at most 14 qubits and
/// [`DensityMatrix::DEFAULT_MAX_BRANCHES`] outcome paths).
pub fn outcome_average(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
) -> Result<OutcomeAverage, SimError> {
    DensityMatrix::outcome_average(circuit, noise, SimOptions::default())
}

/// Exact `⟨ψ|O|ψ⟩` for the final state of a bound circuit without measurements.
pub fn expectation(circuit: &Circuit, observable: &Observable) -> Result<f64, SimError> {
    StateVector::from_circuit(circuit)?.expectation(observable)
}

/// `⟨ψ|O|ψ⟩` for the final state of a bound circuit without measurements, on up to 10 000
/// qubits: the observable's Pauli strings move back through the circuit, small ones are
/// dropped as `options` say, and the result reports a guaranteed bound on what that cost
/// ([`qcore_sim::pauli_prop`]).
///
/// `terms` are `(label, coeff)` pairs of any width, the rightmost character on qubit 0.
/// It suits observables on few qubits and circuits that are shallow, close to Clifford or
/// weakly rotating; elsewhere the bound grows past the observable's own range
/// ([`PauliPropagation::bound_is_informative`]) and the error is not known.
pub fn pauli_propagation(
    circuit: &Circuit,
    terms: &[(&str, f64)],
    options: PauliPropagationOptions,
) -> Result<PauliPropagation, SimError> {
    qcore_sim::pauli_prop::propagate(circuit, terms, options)
}

/// [`pauli_propagation`] of sparse `(letters, qubits, coeff)` terms, the `k`-th letter
/// acting on `qubits[k]`, as [`Session::expectation_sparse`] takes them.
pub fn pauli_propagation_sparse(
    circuit: &Circuit,
    terms: &[(&str, &[usize], f64)],
    options: PauliPropagationOptions,
) -> Result<PauliPropagation, SimError> {
    let labels = session::dense_labels(circuit.num_qubits(), terms)?;
    let refs: Vec<(&str, f64)> = labels.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    pauli_propagation(circuit, &refs, options)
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
    fn pauli_propagation_takes_dense_and_sparse_terms_of_any_width() {
        let mut c = ghz(100).unwrap();
        c.rx(0.4, 99).unwrap();
        let options = PauliPropagationOptions::default();
        let ends: (&str, &[usize], f64) = ("ZZ", &[99, 0], 2.0);
        let sparse = pauli_propagation_sparse(&c, &[ends], options).unwrap();
        assert!((sparse.value - 2.0 * 0.4f64.cos()).abs() < 1e-15);
        assert_eq!((sparse.error_bound, sparse.observable_norm), (0.0, 2.0));
        let label = format!("Z{}Z", "I".repeat(98));
        assert_eq!(
            pauli_propagation(&c, &[(&label, 2.0)], options).unwrap(),
            sparse
        );
        assert_eq!(
            pauli_propagation_sparse(&c, &[("Z", &[100], 1.0)], options),
            Err(SimError::InvalidObservable(
                qcore_ir::IrError::QubitOutOfRange {
                    qubit: 100,
                    num_qubits: 100
                }
            ))
        );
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
