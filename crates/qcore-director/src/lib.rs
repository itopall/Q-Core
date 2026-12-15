//! Quantum director for games: keyed seed streams, state preparation, enemy
//! intent and pack correlation.
//!
//! Outcome indices follow Q-Core's little-endian convention: qubit `q` is bit
//! `q` of the basis-state index. All randomness is derived through
//! [`qcore_sim::SeededRng`], and every operation returns errors instead of
//! panicking.

mod intent;
mod pack;
mod prep;
mod seed;

pub use intent::{
    decide_intent, event_pattern, intent_circuit, intent_distribution, Disposition, Event,
    EventKind, Intent, INTENT_QUBITS, MAX_EVENT_MAGNITUDE,
};
pub use pack::{decide_pack, pack_circuit, pack_distribution, MAX_PACK_MEMBERS};
pub use prep::{distribution_qubits, prepare_distribution, MAX_DISTRIBUTION_QUBITS};
pub use seed::stream_seed;

use std::fmt;

use qcore_ir::IrError;
use qcore_sim::SimError;

/// Errors raised by director state preparation, circuit construction and execution.
#[derive(Clone, Debug, PartialEq)]
pub enum DirectorError {
    /// No weights were supplied to [`prepare_distribution`].
    EmptyWeights,
    /// More than `2^MAX_DISTRIBUTION_QUBITS` weights were supplied.
    TooManyWeights { len: usize, max: usize },
    /// A weight was negative or not finite (`NaN`, `±inf`).
    InvalidWeight { index: usize, value: f64 },
    /// All supplied weights were zero, leaving no valid probability distribution.
    ZeroTotalWeight,
    /// An event name did not match any [`EventKind`] variant.
    UnknownEventKind { name: String },
    /// An event magnitude was non-finite or outside `0.0..=MAX_EVENT_MAGNITUDE`.
    InvalidMagnitude { value: f64 },
    /// A pack coupling strength was non-finite or outside `0.0..=1.0`.
    InvalidStrength { value: f64 },
    /// A pack was constructed with zero members.
    EmptyPack,
    /// A pack exceeded [`MAX_PACK_MEMBERS`].
    TooManyPackMembers { len: usize, max: usize },
    /// Pack `dispositions` and `events` slices had different lengths.
    PackLengthMismatch { dispositions: usize, events: usize },
    /// Error returned by `qcore-ir` while building a circuit.
    Ir(IrError),
    /// Error returned by `qcore-sim` while simulating a circuit.
    Sim(SimError),
}

impl fmt::Display for DirectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirectorError::EmptyWeights => write!(f, "weights must not be empty"),
            DirectorError::TooManyWeights { len, max } => {
                write!(f, "got {len} weights, at most {max} are supported")
            }
            DirectorError::InvalidWeight { index, value } => {
                write!(
                    f,
                    "weight at index {index} must be finite and non-negative, got {value}"
                )
            }
            DirectorError::ZeroTotalWeight => {
                write!(f, "at least one weight must be positive")
            }
            DirectorError::UnknownEventKind { name } => {
                write!(f, "unknown event kind {name:?}")
            }
            DirectorError::InvalidMagnitude { value } => {
                write!(
                    f,
                    "event magnitude must be finite and in 0.0..={MAX_EVENT_MAGNITUDE}, got {value}"
                )
            }
            DirectorError::InvalidStrength { value } => {
                write!(
                    f,
                    "pack coupling strength must be finite and in 0.0..=1.0, got {value}"
                )
            }
            DirectorError::EmptyPack => write!(f, "pack must have at least one member"),
            DirectorError::TooManyPackMembers { len, max } => {
                write!(f, "got {len} pack members, at most {max} are supported")
            }
            DirectorError::PackLengthMismatch {
                dispositions,
                events,
            } => {
                write!(
                    f,
                    "pack dispositions length ({dispositions}) does not match events length ({events})"
                )
            }
            DirectorError::Ir(err) => write!(f, "circuit error: {err}"),
            DirectorError::Sim(err) => write!(f, "simulation error: {err}"),
        }
    }
}

impl std::error::Error for DirectorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DirectorError::Ir(err) => Some(err),
            DirectorError::Sim(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IrError> for DirectorError {
    fn from(err: IrError) -> Self {
        DirectorError::Ir(err)
    }
}

impl From<SimError> for DirectorError {
    fn from(err: SimError) -> Self {
        DirectorError::Sim(err)
    }
}
