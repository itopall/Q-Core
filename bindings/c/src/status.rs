//! Status codes, the mapping from Q-Core's errors, and the per-thread last error.
#![forbid(unsafe_code)]

use std::cell::RefCell;

use qcore_director::register::RegisterError;
use qcore_director::{DirectorError, ReplayError};
use qcore_ir::IrError;
use qcore_rt::SaveError;
use qcore_sim::SimError;

/// The call succeeded.
pub const QCORE_OK: i32 = 0;
/// A required pointer is NULL.
pub const QCORE_NULL_POINTER: i32 = 1;
/// Text is not valid UTF-8.
pub const QCORE_INVALID_UTF8: i32 = 2;
/// A misaligned pointer, an unknown code, a wrong count, a value out of range or an
/// invalid key.
pub const QCORE_INVALID_ARGUMENT: i32 = 3;
/// The output does not fit in the buffer.
pub const QCORE_BUFFER_TOO_SMALL: i32 = 4;
/// More qubits than `QCORE_MAX_QUBITS`.
pub const QCORE_TOO_MANY_QUBITS: i32 = 5;
/// The simulator refused the call for another reason, or a key has no decisions left.
pub const QCORE_ENGINE_ERROR: i32 = 6;
/// A replay log is not well formed.
pub const QCORE_REPLAY_FORMAT: i32 = 7;
/// A replay log was written by another Q-Core version.
pub const QCORE_REPLAY_VERSION: i32 = 8;
/// A replay log does not reproduce its results.
pub const QCORE_REPLAY_MISMATCH: i32 = 9;
/// The call panicked, which is a bug in Q-Core. Its handle now accepts only `free`.
pub const QCORE_PANIC: i32 = 10;
/// An earlier call on this handle panicked.
pub const QCORE_POISONED: i32 = 11;
/// The bytes are not a saved session, or they were damaged.
pub const QCORE_SAVE_FORMAT: i32 = 12;

/// A refused call: its status code and its message.
#[derive(Debug)]
pub(crate) struct Failure {
    pub(crate) status: i32,
    pub(crate) message: String,
}

impl Failure {
    pub(crate) fn new(status: i32, message: impl Into<String>) -> Self {
        Failure {
            status,
            message: message.into(),
        }
    }
}

impl From<SimError> for Failure {
    fn from(error: SimError) -> Self {
        let status = match error {
            SimError::TooManyQubits { .. } => QCORE_TOO_MANY_QUBITS,
            SimError::QubitOutOfRange { .. } | SimError::InvalidProbability => {
                QCORE_INVALID_ARGUMENT
            }
            _ => QCORE_ENGINE_ERROR,
        };
        Failure::new(status, error.to_string())
    }
}

impl From<IrError> for Failure {
    fn from(error: IrError) -> Self {
        let status = match error {
            IrError::QubitOutOfRange { .. }
            | IrError::DuplicateQubit { .. }
            | IrError::NonFiniteAngle => QCORE_INVALID_ARGUMENT,
            _ => QCORE_ENGINE_ERROR,
        };
        Failure::new(status, error.to_string())
    }
}

impl From<DirectorError> for Failure {
    fn from(error: DirectorError) -> Self {
        use DirectorError as E;
        let status = match &error {
            E::EmptyWeights
            | E::TooManyWeights { .. }
            | E::InvalidWeight { .. }
            | E::ZeroTotalWeight
            | E::UnknownEventKind { .. }
            | E::UnknownIntent { .. }
            | E::InvalidKey { .. }
            | E::InvalidMagnitude { .. }
            | E::InvalidStrength { .. }
            | E::InvalidDecoherence { .. }
            | E::EmptyPack
            | E::TooManyPackMembers { .. }
            | E::PackLengthMismatch { .. }
            | E::DecoherenceLengthMismatch { .. }
            | E::EmptyWorld
            | E::TooManyFactors { .. }
            | E::EmptyFactorName { .. }
            | E::DuplicateFactorName { .. }
            | E::InvalidPrior { .. }
            | E::LinkIndexOutOfRange { .. }
            | E::SelfLink { .. }
            | E::InvalidLinkStrength { .. }
            | E::UnknownFactor { .. }
            | E::UnreachableConditionalProbability { .. }
            | E::InvalidLootTableSize { .. }
            | E::InvalidLuck { .. } => QCORE_INVALID_ARGUMENT,
            // The caller passes no circuit, so a circuit or simulator error is not about
            // an argument.
            E::CounterOverflow { .. } | E::Ir(_) | E::Sim(_) => QCORE_ENGINE_ERROR,
        };
        Failure::new(status, error.to_string())
    }
}

impl From<RegisterError> for Failure {
    fn from(error: RegisterError) -> Self {
        use RegisterError as E;
        match error {
            E::Weights(error) => error.into(),
            E::Sim(error) => error.into(),
            E::NoQubits
            | E::QubitOutOfRange { .. }
            | E::RepeatedQubit { .. }
            | E::QubitInUse { .. }
            | E::TooFewQubits { .. }
            | E::InvalidAgreement { .. }
            | E::InvalidAngle { .. } => Failure::new(QCORE_INVALID_ARGUMENT, error.to_string()),
            // The kind of session, not an argument, is what does not fit.
            E::NeedsPureState => Failure::new(QCORE_ENGINE_ERROR, error.to_string()),
        }
    }
}

impl From<SaveError> for Failure {
    fn from(error: SaveError) -> Self {
        use SaveError as E;
        let status = match error {
            E::Sim(error) => return error.into(),
            // No session of this library has a part that cannot be saved.
            E::Unsupported { .. } => QCORE_ENGINE_ERROR,
            E::NotASave
            | E::UnknownVersion { .. }
            | E::UnknownEngine { .. }
            | E::WrongLength { .. }
            | E::Damaged
            | E::InvalidState => QCORE_SAVE_FORMAT,
        };
        Failure::new(status, error.to_string())
    }
}

/// The failure of a replay and its 1-based line, 0 when the error has none.
pub(crate) fn replay_failure(error: &ReplayError) -> (Failure, u64) {
    let (status, line) = match error {
        ReplayError::MissingHeader | ReplayError::UnsupportedFormat { .. } => {
            (QCORE_REPLAY_FORMAT, 0)
        }
        ReplayError::Malformed { line, .. } => (QCORE_REPLAY_FORMAT, *line),
        ReplayError::VersionMismatch { .. } => (QCORE_REPLAY_VERSION, 0),
        ReplayError::CounterMismatch { line, .. }
        | ReplayError::Mismatch { line, .. }
        | ReplayError::Director { line, .. } => (QCORE_REPLAY_MISMATCH, *line),
    };
    (Failure::new(status, error.to_string()), line as u64)
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Keeps `message` for `qcore_last_error` on this thread. A thread that is shutting down
/// may have dropped its slot already; the status code still reaches the caller.
pub(crate) fn record(message: String) {
    let _ = LAST_ERROR.try_with(|slot| slot.replace(message));
}

pub(crate) fn last_message() -> String {
    LAST_ERROR
        .try_with(|slot| slot.borrow().clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codes no call through the C functions can reach in a test.
    #[test]
    fn rare_director_errors_are_engine_errors() {
        let key = "k".to_owned();
        for error in [
            DirectorError::CounterOverflow { key },
            DirectorError::Sim(SimError::TooManyQubits {
                requested: 40,
                max: 30,
            }),
            DirectorError::Ir(IrError::QubitOutOfRange {
                qubit: 3,
                num_qubits: 2,
            }),
        ] {
            let text = error.to_string();
            let failure = Failure::from(error);
            assert_eq!(
                (failure.status, failure.message),
                (QCORE_ENGINE_ERROR, text)
            );
        }
    }
}
