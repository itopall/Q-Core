//! Simulation backends (state vector first) behind a capability-declaring Backend trait.

mod blocking;
mod fusion;
pub mod gates;
mod kernels;
pub mod rng;
pub mod statevector;

pub use rng::{RandomSource, SeededRng};
pub use statevector::{SimOptions, StateVector};

use qcore_ir::Circuit;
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
    /// A state-vector snapshot was requested for a circuit with measure/reset.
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
                    "circuit contains measure or reset; no single final state exists"
                )
            }
            SimError::UnboundParameters { count } => {
                write!(f, "circuit has {count} unbound parameters; bind them first")
            }
            SimError::ObservableSizeMismatch { state, observable } => write!(
                f,
                "observable acts on {observable} qubits, state has {state}"
            ),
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
}

/// Dense state-vector backend.
#[derive(Clone, Debug)]
pub struct StateVectorBackend {
    max_qubits: usize,
    options: SimOptions,
}

impl StateVectorBackend {
    /// Backend limited to `max_qubits` (capped at [`StateVector::HARD_MAX_QUBITS`]).
    pub fn with_max_qubits(max_qubits: usize) -> Self {
        Self {
            max_qubits: max_qubits.min(StateVector::HARD_MAX_QUBITS),
            options: SimOptions::default(),
        }
    }

    /// The same backend with different execution options.
    pub fn with_options(mut self, options: SimOptions) -> Self {
        self.options = options;
        self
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
            noise: false,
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
        let mut sv = StateVector::zero_with(circuit.num_qubits(), self.options)?;
        let mut clbits = vec![false; circuit.num_clbits()];
        sv.run_ops(circuit, rng, &mut clbits)?;
        Ok(clbits)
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
}
