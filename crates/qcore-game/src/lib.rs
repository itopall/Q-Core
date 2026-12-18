//! Plain-Rust rules and levels for the Q-Core circuit puzzle.
//!
//! Outcome indices follow Q-Core's little-endian convention: qubit `q` is bit `q`
//! of the basis-state index. Level evaluation compares exact probabilities from
//! [`qcore_rt::Session::probabilities`] against the level's target distribution
//! rather than sampled counts: state-vector probabilities on a noiseless level,
//! density-matrix probabilities with the level's gate errors on a noisy one
//! ([`LevelNoise`]).

mod board;
mod gate;
mod level;

pub use board::{Board, Placement, Slot, MAX_QUBITS, MIN_QUBITS};
pub use gate::Gate;
pub use level::{chapters, levels, Chapter, Level, LevelNoise, DEFAULT_TOLERANCE};

use std::fmt;

use qcore_ir::IrError;
use qcore_rt::Session;
use qcore_sim::{NoiseModel, PauliChannel, SimError, SimOptions};

/// Errors raised by puzzle parsing, board manipulation, or evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameError {
    /// Gate string identifier is not one of the supported puzzle gates.
    UnknownGate { id: String },
    /// Board qubit count is outside `MIN_QUBITS..=MAX_QUBITS`.
    InvalidQubitCount { num_qubits: usize },
    /// Board column count must be at least 1.
    InvalidColumnCount { num_columns: usize },
    /// Column index is out of range for the board.
    ColumnOutOfRange { column: usize, num_columns: usize },
    /// Qubit index is out of range for the board.
    QubitOutOfRange { qubit: usize, num_qubits: usize },
    /// A two-qubit gate named the same qubit for both ends.
    DuplicateQubit { qubit: usize },
    /// A gate received the wrong number of qubits.
    InvalidGateArity {
        gate: Gate,
        expected: usize,
        got: usize,
    },
    /// The target slot in the column is already occupied.
    SlotOccupied { column: usize, qubit: usize },
    /// The gate is not permitted by the board's level rules.
    GateNotAllowed { gate: Gate },
    /// Placing another gate would exceed the board's gate budget.
    BudgetExceeded { budget: usize },
    /// Board qubit count does not match the level being evaluated.
    BoardLevelMismatch {
        board_qubits: usize,
        level_qubits: usize,
    },
    /// Level definition is malformed (target length, tolerance or noise).
    InvalidLevel { reason: String },
    /// Error returned by `qcore-ir` while building a circuit.
    Ir(IrError),
    /// Error returned by `qcore-sim` while simulating the circuit.
    Sim(SimError),
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GameError::UnknownGate { id } => write!(f, "unknown puzzle gate {id:?}"),
            GameError::InvalidQubitCount { num_qubits } => write!(
                f,
                "board qubit count {num_qubits} out of range ({MIN_QUBITS}..={MAX_QUBITS})"
            ),
            GameError::InvalidColumnCount { num_columns } => {
                write!(f, "board needs at least 1 column, got {num_columns}")
            }
            GameError::ColumnOutOfRange {
                column,
                num_columns,
            } => write!(f, "column {column} out of range for {num_columns} columns"),
            GameError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range for {num_qubits} qubits")
            }
            GameError::DuplicateQubit { qubit } => {
                write!(f, "two-qubit gate cannot use qubit {qubit} twice")
            }
            GameError::InvalidGateArity {
                gate,
                expected,
                got,
            } => write!(f, "gate {gate} expects {expected} qubit(s), got {got}"),
            GameError::SlotOccupied { column, qubit } => {
                write!(f, "slot (column {column}, qubit {qubit}) is already used")
            }
            GameError::GateNotAllowed { gate } => {
                write!(f, "gate {gate} is not allowed in this level")
            }
            GameError::BudgetExceeded { budget } => {
                write!(f, "gate budget of {budget} exceeded")
            }
            GameError::BoardLevelMismatch {
                board_qubits,
                level_qubits,
            } => write!(
                f,
                "board has {board_qubits} qubits, level requires {level_qubits}"
            ),
            GameError::InvalidLevel { reason } => write!(f, "invalid level: {reason}"),
            GameError::Ir(err) => write!(f, "circuit error: {err}"),
            GameError::Sim(err) => write!(f, "simulation error: {err}"),
        }
    }
}

impl std::error::Error for GameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GameError::Ir(err) => Some(err),
            GameError::Sim(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IrError> for GameError {
    fn from(err: IrError) -> Self {
        GameError::Ir(err)
    }
}

impl From<SimError> for GameError {
    fn from(err: SimError) -> Self {
        GameError::Sim(err)
    }
}

/// Exact evaluation of a [`Board`] against a [`Level`].
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// Exact outcome probabilities indexed with qubit `q` as bit `q`.
    pub probabilities: Vec<f64>,
    /// Largest absolute difference between `probabilities` and `level.target`.
    pub max_diff: f64,
    /// `true` when `max_diff <= level.tolerance`.
    pub solved: bool,
}

/// Evaluates `board` against `level` using exact probabilities.
///
/// Builds the board's circuit, runs it on a fresh [`qcore_rt::Session`], and
/// compares `Session::probabilities()` against `level.target`. A noiseless level
/// runs on the state vector; a level with [`LevelNoise`] runs on the density
/// matrix with a depolarizing error after every gate, applied as a channel, so the
/// result is exact and takes no random draws.
pub fn evaluate(board: &Board, level: &Level) -> Result<Evaluation, GameError> {
    if board.num_qubits() != level.num_qubits {
        return Err(GameError::BoardLevelMismatch {
            board_qubits: board.num_qubits(),
            level_qubits: level.num_qubits,
        });
    }
    let expected_outcomes = 1usize << level.num_qubits;
    if level.target.len() != expected_outcomes {
        return Err(GameError::InvalidLevel {
            reason: format!(
                "target length {} does not match 2^{} = {}",
                level.target.len(),
                level.num_qubits,
                expected_outcomes
            ),
        });
    }
    if !level.tolerance.is_finite() || level.tolerance < 0.0 {
        return Err(GameError::InvalidLevel {
            reason: format!(
                "tolerance must be finite and non-negative, got {}",
                level.tolerance
            ),
        });
    }
    if level.target.iter().any(|p| !p.is_finite()) {
        return Err(GameError::InvalidLevel {
            reason: "target probabilities must be finite".to_owned(),
        });
    }

    let circuit = board.to_circuit()?;
    let mut session = level.session(0)?;
    session.apply(&circuit)?;
    let probabilities = session.probabilities()?;

    let max_diff = probabilities
        .iter()
        .zip(&level.target)
        .map(|(p, t)| (p - t).abs())
        .fold(0.0_f64, f64::max);
    let solved = max_diff <= level.tolerance;

    Ok(Evaluation {
        probabilities,
        max_diff,
        solved,
    })
}

impl Level {
    /// A fresh session on this level's qubits, seeded with `seed`: the state vector
    /// for a noiseless level, the density matrix with the level's gate errors for a
    /// noisy one. [`evaluate`] runs on `session(0)`; a game measures a board on it
    /// with the player's seed, so a noisy level's sampled outcome shows its noise.
    pub fn session(&self, seed: u64) -> Result<Session, GameError> {
        Ok(match &self.noise {
            None => Session::new(self.num_qubits, seed)?,
            Some(noise) => Session::with_density_matrix(
                self.num_qubits,
                seed,
                SimOptions::default(),
                Some(noise_model(noise)?),
            )?,
        })
    }
}

/// The depolarizing [`NoiseModel`] of `noise`, after checking both probabilities.
fn noise_model(noise: &LevelNoise) -> Result<NoiseModel, GameError> {
    for (name, p) in [
        ("one_qubit", noise.one_qubit),
        ("two_qubit", noise.two_qubit),
    ] {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(GameError::InvalidLevel {
                reason: format!("noise {name} must be a probability in [0, 1], got {p}"),
            });
        }
    }
    let invalid = |err: qcore_sim::NoiseError| GameError::InvalidLevel {
        reason: format!("noise: {err}"),
    };
    NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, noise.one_qubit).map_err(invalid)?)
        .and_then(|model| {
            model.with_two_qubit_error(PauliChannel::depolarizing(2, noise.two_qubit)?)
        })
        .map_err(invalid)
}
