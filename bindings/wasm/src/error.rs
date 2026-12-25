//! Failures and the JavaScript `Error` they become.

use js_sys::Reflect;
use qcore_director::{DirectorError, ReplayError};
use qcore_ir::IrError;
use qcore_sim::SimError;
use wasm_bindgen::JsValue;

/// The names of `docs/c-abi.md` D4 that apply here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    InvalidArgument,
    TooManyQubits,
    EngineError,
    ReplayFormat,
    ReplayVersion,
    ReplayMismatch,
}

impl Code {
    fn as_str(self) -> &'static str {
        match self {
            Code::InvalidArgument => "QCORE_INVALID_ARGUMENT",
            Code::TooManyQubits => "QCORE_TOO_MANY_QUBITS",
            Code::EngineError => "QCORE_ENGINE_ERROR",
            Code::ReplayFormat => "QCORE_REPLAY_FORMAT",
            Code::ReplayVersion => "QCORE_REPLAY_VERSION",
            Code::ReplayMismatch => "QCORE_REPLAY_MISMATCH",
        }
    }
}

/// A refused call. JavaScript receives it as an `Error` with `code` and, for a replay
/// error that has one, `line`.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    code: Code,
    message: String,
    line: Option<usize>,
}

impl Failure {
    pub(crate) fn new(code: Code, message: impl Into<String>) -> Self {
        Failure {
            code,
            message: message.into(),
            line: None,
        }
    }

    pub(crate) fn argument(message: impl Into<String>) -> Self {
        Failure::new(Code::InvalidArgument, message)
    }
}

impl From<Failure> for JsValue {
    fn from(failure: Failure) -> Self {
        let error = JsValue::from(js_sys::Error::new(&failure.message));
        // Setting a property of a fresh `Error` cannot fail.
        let _ = Reflect::set(&error, &"code".into(), &failure.code.as_str().into());
        if let Some(line) = failure.line {
            let _ = Reflect::set(&error, &"line".into(), &(line as f64).into());
        }
        error
    }
}

impl From<SimError> for Failure {
    fn from(error: SimError) -> Self {
        let code = match error {
            SimError::TooManyQubits { .. } => Code::TooManyQubits,
            SimError::QubitOutOfRange { .. } => Code::InvalidArgument,
            _ => Code::EngineError,
        };
        Failure::new(code, error.to_string())
    }
}

impl From<IrError> for Failure {
    fn from(error: IrError) -> Self {
        let code = match error {
            IrError::QubitOutOfRange { .. } | IrError::DuplicateQubit { .. } => {
                Code::InvalidArgument
            }
            _ => Code::EngineError,
        };
        Failure::new(code, error.to_string())
    }
}

impl From<DirectorError> for Failure {
    fn from(error: DirectorError) -> Self {
        let code = match &error {
            // The caller passes no circuit, so a circuit or simulator error is not about
            // an argument. Every other variant describes one.
            DirectorError::CounterOverflow { .. }
            | DirectorError::Ir(_)
            | DirectorError::Sim(_) => Code::EngineError,
            _ => Code::InvalidArgument,
        };
        Failure::new(code, error.to_string())
    }
}

impl From<ReplayError> for Failure {
    fn from(error: ReplayError) -> Self {
        let (code, line) = match &error {
            ReplayError::MissingHeader | ReplayError::UnsupportedFormat { .. } => {
                (Code::ReplayFormat, None)
            }
            ReplayError::Malformed { line, .. } => (Code::ReplayFormat, Some(*line)),
            ReplayError::VersionMismatch { .. } => (Code::ReplayVersion, None),
            ReplayError::CounterMismatch { line, .. }
            | ReplayError::Mismatch { line, .. }
            | ReplayError::Director { line, .. } => (Code::ReplayMismatch, Some(*line)),
        };
        Failure {
            code,
            message: error.to_string(),
            line,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Errors no call from JavaScript can reach in a test.
    #[test]
    fn rare_director_errors_are_engine_errors() {
        for error in [
            DirectorError::CounterOverflow {
                key: "k".to_owned(),
            },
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
            assert_eq!(Failure::from(error), Failure::new(Code::EngineError, text));
        }
    }
}
