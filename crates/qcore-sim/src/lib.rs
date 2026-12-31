//! Simulation backends (state vector first) behind a capability-declaring Backend trait.

pub mod auto;
mod blocking;
mod branch;
pub mod density;
mod frames;
mod fusion;
pub mod gates;
mod kernels;
mod linalg;
pub mod mps;
pub mod noise;
pub mod pauli_prop;
pub mod rng;
pub mod stabilizer;
pub mod statevector;

pub use density::{DensityMatrix, DensityMatrixBackend, OutcomeAverage};
pub use mps::{MpsBackend, MpsOptions, MpsState, TruncationReport};
pub use noise::{
    KrausChannel, NoiseError, NoiseModel, PauliChannel, QuantumError, ReadoutError,
    TwoQubitKrausChannel, MAX_PAULI_QUBITS,
};
pub use pauli_prop::{PauliPropagation, PauliPropagationOptions};
pub use rng::{RandomSource, SeededRng};
pub use stabilizer::{StabilizerBackend, StabilizerState};
pub use statevector::{
    metric_layers, occurrence_metric_to_parameters, Generator, Gradient, Hessian, MetricLayer,
    SimOptions, StateVector, DEFAULT_MAX_WHILE_ITERATIONS,
};

use qcore_ir::{Circuit, Op, Qubit};
use std::fmt;

/// What a backend can run; the runtime checks a circuit against it before execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub max_qubits: usize,
    pub mid_circuit_measurement: bool,
    pub noise: bool,
}

/// Errors raised by a backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimError {
    TooManyQubits {
        requested: usize,
        max: usize,
    },
    /// A state-vector snapshot was requested for a circuit with measure, reset or a
    /// conditional block.
    NonUnitaryCircuit,
    /// The circuit still has parameters; call `Circuit::bind` first.
    UnboundParameters {
        count: usize,
    },
    /// An observable's qubit count differs from the state's.
    ObservableSizeMismatch {
        state: usize,
        observable: usize,
    },
    /// A circuit's qubit count differs from the state's.
    CircuitSizeMismatch {
        state: usize,
        circuit: usize,
    },
    /// A qubit index is not below the state's qubit count.
    QubitOutOfRange {
        qubit: usize,
        num_qubits: usize,
    },
    /// A qubit map for a narrower circuit lists a different number of qubits than the
    /// circuit has.
    QubitMapSizeMismatch {
        circuit: usize,
        qubits: usize,
    },
    /// A qubit map lists the same qubit twice.
    DuplicateQubit {
        qubit: usize,
    },
    /// The stabilizer backend got an op that is not Clifford (`index` in `ops()`).
    NotClifford {
        index: usize,
    },
    /// The backend cannot simulate this noise model (Kraus channels on the stabilizer
    /// backend).
    UnsupportedNoise,
    /// MPS options out of range: a truncation threshold outside `[0, 1)` or a bond cap
    /// of 0.
    InvalidMpsOptions,
    /// The MPS bond cap would have dropped more than the truncation threshold allows,
    /// and the options ask to fail instead.
    TruncationRequired {
        max_bond: usize,
    },
    /// Pauli-propagation options out of range: a coefficient cut-off that is negative or
    /// not finite, or a term limit of 0.
    InvalidPropagationOptions,
    /// Pauli propagation splits a phase on `k` qubits into `2^k − 1` rotations and takes
    /// at most `max` qubits.
    PhaseTooWide {
        qubits: usize,
        max: usize,
    },
    /// A mixed state (density matrix) has no amplitude vector.
    MixedState,
    /// The operation makes a pure state mixed, so it needs a density matrix.
    NeedsDensityMatrix,
    /// A probability is not a finite number in [0, 1].
    InvalidProbability,
    /// Values given as a state are none: the wrong number of them, one that is not
    /// finite, a norm or trace that is not 1, or a density matrix that is not Hermitian.
    InvalidState,
    /// A delay measured in `dt` met a relaxation rule of a noise model without
    /// `NoiseModel::with_dt`.
    MissingDt,
    /// A delay's duration in seconds is not finite, so its relaxation has no channel.
    InvalidDelayTime,
    /// Observable terms given as labels do not form a valid observable.
    InvalidObservable(qcore_ir::IrError),
    /// Parameter values for a gradient do not fit the circuit: a count other than
    /// `num_params` (`IrError::ParamCountMismatch`) or a value that is not finite.
    InvalidParameters(qcore_ir::IrError),
    /// [`DensityMatrix::outcome_average`] would walk more than `max` outcome paths.
    TooManyBranches {
        max: usize,
    },
    /// An `Op::While` entry would run more than `max` iterations
    /// (`SimOptions::max_while_iterations`).
    LoopLimit {
        max: u64,
    },
    /// A [`qcore_ir::Circuit::loop_body`] run on its own reached a top-level `Break` or
    /// `Continue`.
    JumpOutsideLoop,
    /// A [`qcore_ir::Circuit::loop_body`] run on its own reached a gate whose
    /// [`qcore_ir::Angle::Loop`] names a `For` that does not enclose it.
    LoopVarOutOfScope {
        up: u8,
    },
    /// A `Div` met a zero divisor (`docs/classical-variables.md` D2).
    DivisionByZero,
    /// A `Float` cast to `to` was NaN or did not fit once truncated
    /// (`docs/classical-extensions.md` D2); `bits` is the float's bit pattern.
    CastOutOfRange {
        bits: u64,
        to: qcore_ir::ClassicalType,
    },
    /// An `Index` read or wrote a bit at or past its value's width.
    IndexOutOfRange {
        index: u64,
        width: u8,
    },
    /// A circuit's clbits or variable declarations do not match the classical state it
    /// was given: a session's shared register and variables (`docs/session-state.md`,
    /// D2), a register of the wrong length, an unknown variable or invalid declarations.
    ClassicalStateMismatch,
    /// A value given for a variable does not fit its type.
    ValueOutOfRange {
        value: u64,
        ty: qcore_ir::ClassicalType,
    },
    /// A natural-gradient solve met a matrix `g + εI` that is not positive definite:
    /// the Cholesky pivot of row `pivot` was not above `1e-12` times the largest
    /// diagonal entry (`docs/variational-extensions.md`, D3).
    NotPositiveDefinite {
        pivot: usize,
    },
    /// A natural-gradient regularisation `ε` that is negative or not finite.
    InvalidRegularization,
}

/// Checks the classical state a carrying run entry is given against `circuit`: one
/// bit per clbit, one value per declared variable, each value fitting its type.
pub(crate) fn check_classical(
    circuit: &Circuit,
    clbits: &[bool],
    values: &[u64],
) -> Result<(), SimError> {
    if clbits.len() != circuit.num_clbits() || values.len() != circuit.vars().len() {
        return Err(SimError::ClassicalStateMismatch);
    }
    for (decl, &value) in circuit.vars().iter().zip(values) {
        if !decl.ty.fits(value) {
            return Err(SimError::ValueOutOfRange { value, ty: decl.ty });
        }
    }
    Ok(())
}

/// The declared initial value of each of `circuit`'s variables.
pub(crate) fn initial_values(circuit: &Circuit) -> Vec<u64> {
    circuit.vars().iter().map(|d| d.init).collect()
}

impl From<qcore_ir::EvalError> for SimError {
    fn from(error: qcore_ir::EvalError) -> Self {
        match error {
            qcore_ir::EvalError::DivisionByZero => SimError::DivisionByZero,
            qcore_ir::EvalError::CastOutOfRange { bits, to } => {
                SimError::CastOutOfRange { bits, to }
            }
            qcore_ir::EvalError::IndexOutOfRange { index, width } => {
                SimError::IndexOutOfRange { index, width }
            }
        }
    }
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::TooManyQubits { requested, max } => {
                write!(
                    f,
                    "{requested} qubits requested, backend supports at most {max}"
                )
            }
            SimError::NonUnitaryCircuit => {
                write!(
                    f,
                    "circuit contains measure, reset or a conditional block; no single final state exists"
                )
            }
            SimError::UnboundParameters { count } => {
                write!(f, "circuit has {count} unbound parameters; bind them first")
            }
            SimError::ObservableSizeMismatch { state, observable } => write!(
                f,
                "observable acts on {observable} qubits, state has {state}"
            ),
            SimError::CircuitSizeMismatch { state, circuit } => {
                write!(f, "circuit has {circuit} qubits, state has {state}")
            }
            SimError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range for {num_qubits} qubits")
            }
            SimError::QubitMapSizeMismatch { circuit, qubits } => write!(
                f,
                "circuit has {circuit} qubits, qubit map lists {qubits}"
            ),
            SimError::DuplicateQubit { qubit } => {
                write!(f, "qubit {qubit} appears twice in the qubit map")
            }
            SimError::NotClifford { index } => write!(
                f,
                "op {index} is not a Clifford operation; use the state-vector backend"
            ),
            SimError::NeedsDensityMatrix => {
                write!(f, "this operation needs a density-matrix session")
            }
            SimError::InvalidProbability => {
                write!(f, "a probability must be a finite number in [0, 1]")
            }
            SimError::InvalidState => write!(f, "the values do not form a normalised state"),
            SimError::InvalidMpsOptions => write!(
                f,
                "MPS truncation threshold must be in [0, 1) and the bond cap at least 1"
            ),
            SimError::TruncationRequired { max_bond } => write!(
                f,
                "the circuit needs a bond dimension above {max_bond}; truncation was disallowed"
            ),
            SimError::InvalidPropagationOptions => write!(
                f,
                "the coefficient cut-off must be finite and at least 0 and the term limit at least 1"
            ),
            SimError::PhaseTooWide { qubits, max } => write!(
                f,
                "a phase gate on {qubits} qubits is too wide for Pauli propagation, which takes at most {max}"
            ),
            SimError::MixedState => write!(
                f,
                "a density matrix is a mixed state and has no amplitudes; use its probabilities or matrix"
            ),
            SimError::MissingDt => write!(
                f,
                "a delay in dt needs the noise model's dt (seconds per sample) for its relaxation"
            ),
            SimError::InvalidDelayTime => {
                write!(f, "a delay's duration in seconds is not finite")
            }
            SimError::InvalidObservable(e) => write!(f, "invalid observable: {e}"),
            SimError::InvalidParameters(e) => write!(f, "invalid parameter values: {e}"),
            SimError::TooManyBranches { max } => write!(
                f,
                "the circuit has more than {max} outcome paths to average over"
            ),
            SimError::JumpOutsideLoop => write!(
                f,
                "a loop body circuit ran on its own reached `break` or `continue` outside any loop"
            ),
            SimError::LoopVarOutOfScope { up } => write!(
                f,
                "a loop body circuit ran on its own reached a loop angle of the for loop {up} \
                 level(s) out, which does not enclose it"
            ),
            SimError::DivisionByZero => write!(f, "an expression divided by zero"),
            SimError::CastOutOfRange { bits, to } => write!(
                f,
                "the float {} does not fit {to} once truncated",
                f64::from_bits(*bits)
            ),
            SimError::IndexOutOfRange { index, width } => {
                write!(f, "index {index} out of range for a {width}-bit value")
            }
            SimError::ClassicalStateMismatch => write!(
                f,
                "the circuit's clbits or variables do not match the classical state it was given"
            ),
            SimError::ValueOutOfRange { value, ty } => {
                write!(f, "value {value} does not fit the variable's type {ty}")
            }
            SimError::NotPositiveDefinite { pivot } => write!(
                f,
                "the regularised metric is not positive definite (pivot {pivot}); raise the regularization"
            ),
            SimError::InvalidRegularization => {
                write!(f, "the regularization must be finite and at least 0")
            }
            SimError::LoopLimit { max } => {
                write!(f, "a while loop ran more than {max} iterations in one entry")
            }
            SimError::UnsupportedNoise => {
                write!(
                    f,
                    "this backend supports only Pauli gate errors and readout errors"
                )
            }
        }
    }
}

impl std::error::Error for SimError {}

/// A simulator that executes one shot of a circuit at a time.
pub trait Backend {
    fn name(&self) -> &str;
    fn capabilities(&self) -> Capabilities;
    /// Runs the circuit once from |0…0⟩ and returns the classical register.
    fn run_shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError>;

    /// Runs `shots` shots from |0…0⟩, passing each classical register to `record`.
    ///
    /// The default runs [`Backend::run_shot`] once per shot; backends may do less work
    /// when the outcome distribution allows it.
    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        for _ in 0..shots {
            record(&self.run_shot(circuit, rng)?);
        }
        Ok(())
    }
}

/// The `(qubit, clbit)` pairs of `circuit`'s measurements, in order, if they are all
/// terminal: no reset, no control flow, and no op touches a qubit after it was measured (measuring it
/// again is fine — the outcome repeats; a delay is the identity). `None` otherwise.
/// Only for runs without gate errors, where a delay carries no error.
fn terminal_measurements(circuit: &Circuit) -> Option<Vec<(Qubit, usize)>> {
    let mut measured = vec![false; circuit.num_qubits()];
    let mut out = Vec::new();
    for op in circuit.ops() {
        match *op {
            Op::Measure { qubit, clbit } => {
                measured[qubit] = true;
                out.push((qubit, clbit));
            }
            Op::Reset { .. } => return None,
            _ if op.is_control_flow() => return None,
            Op::Delay { .. } => {}
            _ => {
                if op.qubits().iter().any(|&q| measured[q]) {
                    return None;
                }
            }
        }
    }
    Some(out)
}

/// Dense state-vector backend.
#[derive(Clone, Debug)]
pub struct StateVectorBackend {
    max_qubits: usize,
    options: SimOptions,
    noise: Option<NoiseModel>,
}

impl StateVectorBackend {
    /// Backend limited to `max_qubits` (capped at [`StateVector::HARD_MAX_QUBITS`]).
    pub fn with_max_qubits(max_qubits: usize) -> Self {
        Self {
            max_qubits: max_qubits.min(StateVector::HARD_MAX_QUBITS),
            options: SimOptions::default(),
            noise: None,
        }
    }

    /// The same backend with different execution options.
    pub fn with_options(mut self, options: SimOptions) -> Self {
        self.options = options;
        self
    }

    /// The same backend with gate and readout errors (quantum trajectories: each shot
    /// samples its errors first, see [`noise`]).
    pub fn with_noise(mut self, noise: NoiseModel) -> Self {
        self.noise = Some(noise);
        self
    }

    fn gate_noise(&self) -> bool {
        self.noise.as_ref().is_some_and(NoiseModel::has_gate_errors)
    }
}

impl StateVectorBackend {
    /// Shots of a circuit without gate errors through an outcome tree of at most
    /// `budget` bytes; the same bits as [`Backend::run_shot`] per shot.
    pub(crate) fn run_tree(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
        budget: usize,
    ) -> Result<(), SimError> {
        if shots == 0 {
            return Ok(());
        }
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        statevector::check_bound(circuit)?;
        let measured = noise::measured_clbits(circuit);
        let readout = self.noise.as_ref().filter(|_| circuit.has_conditions());
        let fresh = || statevector::Walker::new(circuit, self.options, readout);
        let mut finish = |clbits: &mut [bool], rng: &mut dyn RandomSource| {
            if let Some(noise) = &self.noise {
                noise.misread(clbits, &measured, rng);
            }
        };
        branch::run_tree(&fresh, shots, budget, rng, &mut finish, record)
    }
}

impl Default for StateVectorBackend {
    /// 24 qubits: 256 MiB of amplitudes, a safe default for a desktop.
    fn default() -> Self {
        Self::with_max_qubits(24)
    }
}

impl Backend for StateVectorBackend {
    fn name(&self) -> &str {
        "statevector"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_qubits: self.max_qubits,
            mid_circuit_measurement: true,
            noise: true,
        }
    }

    fn run_shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        statevector::check_bound(circuit)?;
        let mut sv = StateVector::zero_with(circuit.num_qubits(), self.options)?;
        let mut clbits = vec![false; circuit.num_clbits()];
        let mut values = initial_values(circuit);
        match &self.noise {
            Some(noise) => noise.run(&mut sv, circuit, rng, &mut clbits, &mut values)?,
            None => sv.run_ops(circuit, rng, &mut clbits, &mut values, None)?,
        }
        Ok(clbits)
    }

    /// When every measurement is terminal and no gate has an error channel, simulates
    /// the unitary part once and draws one basis state per shot from it (one `rng` draw
    /// per shot, then the readout errors); both are exact samples of the same
    /// distribution. Other circuits without gate errors share work across shots in an
    /// outcome tree, with the same bits per seed as running each shot on its own
    /// (see `branch.rs`). Circuits with gate errors run shot by shot.
    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        if self.gate_noise() {
            for _ in 0..shots {
                record(&self.run_shot(circuit, rng)?);
            }
            return Ok(());
        }
        let Some(measurements) = terminal_measurements(circuit) else {
            return self.run_tree(circuit, shots, rng, record, branch::TREE_BUDGET_BYTES);
        };
        if shots == 0 {
            return Ok(());
        }
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        statevector::check_bound(circuit)?;
        let mut unitary = Circuit::new(circuit.num_qubits(), 0);
        for op in circuit.ops() {
            if !matches!(op, Op::Measure { .. }) {
                unitary
                    .push(op.clone())
                    .expect("ops of a valid circuit are valid on a register of the same size");
            }
        }
        let sv = StateVector::from_circuit_with(&unitary, self.options)?;
        let measured = noise::measured_clbits(circuit);
        let mut clbits = vec![false; circuit.num_clbits()];
        for state in sv.sample(shots, rng) {
            for &(qubit, clbit) in &measurements {
                clbits[clbit] = state >> qubit & 1 == 1;
            }
            if let Some(noise) = &self.noise {
                noise.misread(&mut clbits, &measured, rng);
            }
            record(&clbits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_enforces_its_qubit_limit() {
        let backend = StateVectorBackend::with_max_qubits(2);
        let c = Circuit::new(3, 0);
        assert_eq!(
            backend.run_shot(&c, &mut SeededRng::new(0)),
            Err(SimError::TooManyQubits {
                requested: 3,
                max: 2
            })
        );
    }

    #[test]
    fn mid_circuit_measure_and_reuse() {
        // Measure q0 = 1, reset it, measure again = 0.
        let mut c = Circuit::new(1, 2);
        c.x(0)
            .unwrap()
            .measure(0, 0)
            .unwrap()
            .reset(0)
            .unwrap()
            .measure(0, 1)
            .unwrap();
        let bits = StateVectorBackend::default()
            .run_shot(&c, &mut SeededRng::new(1))
            .unwrap();
        assert_eq!(bits, vec![true, false]);
    }

    fn shots(c: &Circuit, n: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut out = Vec::new();
        StateVectorBackend::default()
            .run_shots(c, n, &mut SeededRng::new(seed), &mut |bits| {
                out.push(bits.to_vec())
            })
            .unwrap();
        out
    }

    #[test]
    fn sampled_counts_match_the_exact_probabilities() {
        let gates = |clbits: usize| {
            let mut c = Circuit::new(4, clbits);
            c.h(0).unwrap().ry(0.7, 1).unwrap().cx(0, 2).unwrap();
            c.rx(1.9, 3).unwrap().cp(0.4, 1, 3).unwrap().h(1).unwrap();
            c
        };
        let probs = StateVector::from_circuit(&gates(0))
            .unwrap()
            .probabilities();
        let mut c = gates(4);
        c.measure_all().unwrap();
        let n = 40_000;
        let mut seen = [0usize; 16];
        for bits in shots(&c, n, 5) {
            let state = (0..4).fold(0, |s, q| s | usize::from(bits[q]) << q);
            seen[state] += 1;
        }
        for (state, (&k, &p)) in seen.iter().zip(&probs).enumerate() {
            let f = k as f64 / n as f64;
            let sigma = (p * (1.0 - p) / n as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * sigma + 1e-12,
                "state {state}: {f} vs {p}"
            );
            if p < 1e-15 {
                assert_eq!(k, 0, "state {state} has probability 0");
            }
        }
    }

    #[test]
    fn measured_qubits_reused_later_keep_the_per_shot_path() {
        // Sampling the final state would give q0 = 0 for both clbits.
        let mut gate_after = Circuit::new(1, 2);
        gate_after
            .x(0)
            .unwrap()
            .measure(0, 0)
            .unwrap()
            .x(0)
            .unwrap()
            .measure(0, 1)
            .unwrap();
        let mut reset_after = Circuit::new(2, 2);
        reset_after
            .x(1)
            .unwrap()
            .measure(1, 0)
            .unwrap()
            .reset(0)
            .unwrap()
            .measure(0, 1)
            .unwrap();
        assert!(terminal_measurements(&gate_after).is_none());
        assert!(terminal_measurements(&reset_after).is_none());
        assert!(shots(&gate_after, 50, 0)
            .iter()
            .all(|b| b == &[true, false]));
        assert!(shots(&reset_after, 50, 0)
            .iter()
            .all(|b| b == &[true, false]));
    }

    #[test]
    fn sampled_clbits_follow_the_measure_ops() {
        // q0 = 1, q1 = 0, q2 = 1; clbit 1 is never written.
        let mut c = Circuit::new(3, 4);
        c.x(0).unwrap().x(2).unwrap();
        c.measure(2, 0)
            .unwrap()
            .measure(0, 3)
            .unwrap()
            .measure(1, 2)
            .unwrap()
            .measure(2, 2)
            .unwrap();
        assert_eq!(terminal_measurements(&c).map(|m| m.len()), Some(4));
        // The later measure of q2 overwrites clbit 2, as it would shot by shot.
        assert!(shots(&c, 20, 3)
            .iter()
            .all(|b| b == &[true, false, true, true]));
    }

    #[test]
    fn sampling_draws_once_per_shot_and_repeats_per_seed() {
        let mut c = Circuit::new(3, 3);
        c.h(0)
            .unwrap()
            .h(1)
            .unwrap()
            .cx(1, 2)
            .unwrap()
            .measure_all()
            .unwrap();
        let mut rng = SeededRng::new(9);
        StateVectorBackend::default()
            .run_shots(&c, 100, &mut rng, &mut |_| {})
            .unwrap();
        let mut fresh = SeededRng::new(9);
        (0..100).for_each(|_| {
            fresh.next_f64();
        });
        assert_eq!(rng.next_f64(), fresh.next_f64());
        assert_eq!(shots(&c, 300, 9), shots(&c, 300, 9));
        assert_ne!(shots(&c, 300, 9), shots(&c, 300, 10));
    }

    #[test]
    fn zero_shots_and_limits_behave_as_shot_by_shot() {
        let mut c = Circuit::new(3, 3);
        c.h(0).unwrap().measure_all().unwrap();
        let small = StateVectorBackend::with_max_qubits(2);
        assert!(small
            .run_shots(&c, 0, &mut SeededRng::new(0), &mut |_| panic!("no shots"))
            .is_ok());
        assert_eq!(
            small.run_shots(&c, 1, &mut SeededRng::new(0), &mut |_| {}),
            Err(SimError::TooManyQubits {
                requested: 3,
                max: 2
            })
        );
    }
}
