//! Keeps panics on this side of the C boundary (`docs/c-abi.md`, D5).
#![forbid(unsafe_code)]

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::status::{record, Failure, QCORE_OK, QCORE_PANIC, QCORE_POISONED};

/// The state behind a handle. It refuses every use after a panic, which may have left
/// it half changed.
pub(crate) struct Guarded<T> {
    inner: T,
    poisoned: bool,
}

impl<T> Guarded<T> {
    pub(crate) fn new(inner: T) -> Self {
        Guarded {
            inner,
            poisoned: false,
        }
    }

    /// Runs `body` on the state; a panic in it poisons the handle.
    pub(crate) fn with(
        &mut self,
        body: impl FnOnce(&mut T) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        if self.poisoned {
            return Err(Failure::new(
                QCORE_POISONED,
                "an earlier call on this handle panicked; free it",
            ));
        }
        // Unwind safety: after a panic the state is never used again, only dropped.
        match catch_unwind(AssertUnwindSafe(|| body(&mut self.inner))) {
            Ok(result) => result,
            Err(payload) => {
                self.poisoned = true;
                Err(panic_failure(payload))
            }
        }
    }
}

/// Runs the body of an exported function: returns its status and records the message of
/// a failure.
pub(crate) fn run(body: impl FnOnce() -> Result<(), Failure>) -> i32 {
    match catch(body) {
        Ok(()) => QCORE_OK,
        Err(failure) => {
            record(failure.message);
            failure.status
        }
    }
}

/// [`run`] without touching the last error.
pub(crate) fn run_unrecorded(body: impl FnOnce() -> Result<(), Failure>) -> i32 {
    catch(body).map_or_else(|failure| failure.status, |()| QCORE_OK)
}

fn catch(body: impl FnOnce() -> Result<(), Failure>) -> Result<(), Failure> {
    // Unwind safety: a handle's state has its own guard in `Guarded::with`, and nothing
    // else outlives the call.
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|payload| Err(panic_failure(payload)))
}

fn panic_failure(payload: Box<dyn Any + Send>) -> Failure {
    let text = match payload.downcast::<String>() {
        Ok(text) => *text,
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(text) => (*text).to_owned(),
            Err(other) => {
                // Dropping an unknown payload could panic again, outside the guard.
                std::mem::forget(other);
                "unknown cause".to_owned()
            }
        },
    };
    Failure::new(QCORE_PANIC, format!("Q-Core panicked: {text}"))
}
