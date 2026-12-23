//! Status codes, the mapping from Q-Core's errors, and the per-thread last error.
#![forbid(unsafe_code)]

use std::cell::RefCell;

use qcore_ir::IrError;
use qcore_sim::SimError;

/// The call succeeded.
pub const QCORE_OK: i32 = 0;
/// A required pointer is NULL.
pub const QCORE_NULL_POINTER: i32 = 1;
/// Text is not valid UTF-8.
pub const QCORE_INVALID_UTF8: i32 = 2;
/// A misaligned pointer, an unknown code, a wrong count or a value out of range.
pub const QCORE_INVALID_ARGUMENT: i32 = 3;
/// The output does not fit in the buffer.
pub const QCORE_BUFFER_TOO_SMALL: i32 = 4;
/// More qubits than `QCORE_MAX_QUBITS`.
pub const QCORE_TOO_MANY_QUBITS: i32 = 5;
/// The simulator refused the call for another reason.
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
            SimError::QubitOutOfRange { .. } => QCORE_INVALID_ARGUMENT,
            _ => QCORE_ENGINE_ERROR,
        };
        Failure::new(status, error.to_string())
    }
}

impl From<IrError> for Failure {
    fn from(error: IrError) -> Self {
        let status = match error {
            IrError::QubitOutOfRange { .. } | IrError::DuplicateQubit { .. } => {
                QCORE_INVALID_ARGUMENT
            }
            _ => QCORE_ENGINE_ERROR,
        };
        Failure::new(status, error.to_string())
    }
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
