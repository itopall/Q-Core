//! Puzzle level definitions and the four built-in levels.

use crate::{Board, GameError, Gate, Placement};

/// Default maximum absolute probability difference allowed for a level to count as solved.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// Definition of a circuit puzzle level.
///
/// Outcome probabilities in `target` use Q-Core's little-endian convention:
/// qubit `q` is bit `q` of the outcome index.
#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    /// Stable machine identifier (e.g., `"flip"`).
    pub id: String,
    /// Human-readable level name (e.g., `"Flip"`).
    pub name: String,
    /// Number of qubits (`1..=4`).
    pub num_qubits: usize,
    /// Number of columns on the board.
    pub num_columns: usize,
    /// Maximum number of gates the player may place.
    pub gate_budget: usize,
    /// Gates the player is permitted to place in this level.
    pub allowed_gates: Vec<Gate>,
    /// Target probability distribution over the `2^num_qubits` basis outcomes.
    pub target: Vec<f64>,
    /// Maximum allowed absolute difference between actual and target probabilities.
    pub tolerance: f64,
    /// Reference solution that solves the level within `tolerance`.
    pub solution: Vec<Placement>,
}

impl Level {
    /// Creates an empty [`Board`] configured for this level.
    pub fn board(&self) -> Result<Board, GameError> {
        Board::for_level(self)
    }

    /// Creates a [`Board`] populated with this level's reference `solution`.
    pub fn solved_board(&self) -> Result<Board, GameError> {
        let mut board = Board::for_level(self)?;
        for &placement in &self.solution {
            board.place(placement)?;
        }
        Ok(board)
    }
}

/// Returns the four built-in puzzle levels: Flip, Coin, Bell, and Interference.
pub fn levels() -> Vec<Level> {
    vec![
        Level {
            id: "flip".to_owned(),
            name: "Flip".to_owned(),
            num_qubits: 1,
            num_columns: 2,
            gate_budget: 1,
            allowed_gates: vec![Gate::X],
            target: vec![0.0, 1.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![Placement::single(0, Gate::X, 0)],
        },
        Level {
            id: "coin".to_owned(),
            name: "Coin".to_owned(),
            num_qubits: 1,
            num_columns: 2,
            gate_budget: 1,
            allowed_gates: vec![Gate::H],
            target: vec![0.5, 0.5],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![Placement::single(0, Gate::H, 0)],
        },
        Level {
            id: "bell".to_owned(),
            name: "Bell".to_owned(),
            num_qubits: 2,
            num_columns: 3,
            gate_budget: 2,
            allowed_gates: vec![Gate::H, Gate::CX],
            target: vec![0.5, 0.0, 0.0, 0.5],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::two_qubit(1, Gate::CX, 0, 1),
            ],
        },
        Level {
            id: "interference".to_owned(),
            name: "Interference".to_owned(),
            num_qubits: 1,
            num_columns: 4,
            gate_budget: 3,
            allowed_gates: vec![Gate::H, Gate::Z],
            target: vec![0.0, 1.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::single(1, Gate::Z, 0),
                Placement::single(2, Gate::H, 0),
            ],
        },
    ]
}
