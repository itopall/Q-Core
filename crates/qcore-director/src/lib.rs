//! Quantum director for games: keyed seed streams and state preparation.
//!
//! Outcome indices follow Q-Core's little-endian convention: qubit `q` is bit
//! `q` of the basis-state index. All randomness is derived through
//! [`qcore_sim::SeededRng`], and every operation returns errors instead of
//! panicking.

mod prep;
mod seed;

pub use prep::{distribution_qubits, prepare_distribution, MAX_DISTRIBUTION_QUBITS};
pub use seed::stream_seed;

use std::fmt;

use qcore_ir::IrError;

/// Errors raised by director state preparation and circuit construction.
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
    /// Error returned by `qcore-ir` while building a circuit.
    Ir(IrError),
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
            DirectorError::Ir(err) => write!(f, "circuit error: {err}"),
        }
    }
}

impl std::error::Error for DirectorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DirectorError::Ir(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IrError> for DirectorError {
    fn from(err: IrError) -> Self {
        DirectorError::Ir(err)
    }
}
