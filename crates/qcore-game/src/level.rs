//! Puzzle level definitions, the built-in campaign and its chapters.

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
    /// Gate errors of a noisy level, or `None` for a noiseless one.
    pub noise: Option<LevelNoise>,
}

/// Gate errors of a noisy level: a depolarizing channel after every gate.
///
/// The channel follows Qiskit's convention (`ρ → (1 − p) ρ + p · I / 2^k` on the
/// gate's `k` qubits). Both probabilities must lie in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelNoise {
    /// Depolarizing probability after every one-qubit gate.
    pub one_qubit: f64,
    /// Depolarizing probability after every two-qubit gate.
    pub two_qubit: f64,
}

/// A named group of levels, in play order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chapter {
    /// Human-readable chapter name (e.g., `"Basics"`).
    pub name: String,
    /// Ids of the chapter's levels, in play order.
    pub levels: Vec<String>,
}

/// Returns the campaign's chapters; together they list every level of [`levels`]
/// exactly once.
pub fn chapters() -> Vec<Chapter> {
    [
        ("Basics", &["flip", "coin", "two-coins"][..]),
        ("Entanglement", &["bell", "anti-bell", "ghz"][..]),
        (
            "Interference",
            &["interference", "half-turns", "eighth-turns", "kickback"][..],
        ),
        ("Noise", &["fragile-bell", "fragile-ghz"][..]),
    ]
    .into_iter()
    .map(|(name, ids)| Chapter {
        name: name.to_owned(),
        levels: ids.iter().map(|&id| id.to_owned()).collect(),
    })
    .collect()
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

/// Returns the built-in campaign of twelve levels.
///
/// The first four (Flip, Coin, Bell, Interference) keep their M18 index and data;
/// the others follow in a fixed order, so a saved index stays valid. The last two
/// are noisy ([`LevelNoise`]). [`chapters`] groups them for play.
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
            noise: None,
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
            noise: None,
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
            noise: None,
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
            noise: None,
        },
        Level {
            id: "two-coins".to_owned(),
            name: "Two Coins".to_owned(),
            num_qubits: 2,
            num_columns: 2,
            gate_budget: 2,
            allowed_gates: vec![Gate::H],
            target: vec![0.25, 0.25, 0.25, 0.25],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::single(0, Gate::H, 1),
            ],
            noise: None,
        },
        Level {
            id: "anti-bell".to_owned(),
            name: "Anti-Bell".to_owned(),
            num_qubits: 2,
            num_columns: 4,
            gate_budget: 4,
            allowed_gates: vec![Gate::H, Gate::X, Gate::CX],
            target: vec![0.0, 0.5, 0.5, 0.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::two_qubit(1, Gate::CX, 0, 1),
                Placement::single(2, Gate::X, 1),
            ],
            noise: None,
        },
        Level {
            id: "ghz".to_owned(),
            name: "GHZ".to_owned(),
            num_qubits: 3,
            num_columns: 4,
            gate_budget: 4,
            allowed_gates: vec![Gate::H, Gate::CX],
            target: ghz_target(),
            tolerance: DEFAULT_TOLERANCE,
            solution: ghz_solution(),
            noise: None,
        },
        Level {
            id: "half-turns".to_owned(),
            name: "Half Turns".to_owned(),
            num_qubits: 1,
            num_columns: 5,
            gate_budget: 5,
            allowed_gates: vec![Gate::H, Gate::S],
            target: vec![0.0, 1.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: in_columns(&[Gate::H, Gate::S, Gate::S, Gate::H]),
            noise: None,
        },
        Level {
            id: "eighth-turns".to_owned(),
            name: "Eighth Turns".to_owned(),
            num_qubits: 1,
            num_columns: 6,
            gate_budget: 6,
            allowed_gates: vec![Gate::H, Gate::T],
            target: vec![0.0, 1.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: in_columns(&[Gate::H, Gate::T, Gate::T, Gate::T, Gate::T, Gate::H]),
            noise: None,
        },
        Level {
            id: "kickback".to_owned(),
            name: "Kickback".to_owned(),
            num_qubits: 2,
            num_columns: 4,
            gate_budget: 6,
            allowed_gates: vec![Gate::X, Gate::H, Gate::CX],
            target: vec![0.0, 0.0, 0.0, 1.0],
            tolerance: DEFAULT_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::single(0, Gate::X, 1),
                Placement::single(1, Gate::H, 1),
                Placement::two_qubit(2, Gate::CX, 0, 1),
                Placement::single(3, Gate::H, 0),
                Placement::single(3, Gate::H, 1),
            ],
            noise: None,
        },
        // The reference solution ends 0.025 from the target (the one-qubit error
        // after `H` leaves the outcome probabilities unchanged; the two-qubit error
        // after `CX` gives (1 − p)·[½, 0, 0, ½] + p/4); H, CX, Z, Z, right without
        // noise, ends 0.06775 from it.
        Level {
            id: "fragile-bell".to_owned(),
            name: "Fragile Bell".to_owned(),
            num_qubits: 2,
            num_columns: 6,
            gate_budget: 6,
            allowed_gates: vec![Gate::H, Gate::X, Gate::Z, Gate::CX],
            target: vec![0.5, 0.0, 0.0, 0.5],
            tolerance: FRAGILE_BELL_TOLERANCE,
            solution: vec![
                Placement::single(0, Gate::H, 0),
                Placement::two_qubit(1, Gate::CX, 0, 1),
            ],
            noise: Some(CAMPAIGN_NOISE),
        },
        // The reference solution ends 0.06 from the target; a GHZ that builds its
        // first CX from H, CZ, H, right without noise, ends 0.098475 from it.
        Level {
            id: "fragile-ghz".to_owned(),
            name: "Fragile GHZ".to_owned(),
            num_qubits: 3,
            num_columns: 7,
            gate_budget: 7,
            allowed_gates: vec![Gate::H, Gate::X, Gate::CX, Gate::CZ],
            target: ghz_target(),
            tolerance: FRAGILE_GHZ_TOLERANCE,
            solution: ghz_solution(),
            noise: Some(CAMPAIGN_NOISE),
        },
    ]
}

/// Gate errors of the campaign's noisy levels.
const CAMPAIGN_NOISE: LevelNoise = LevelNoise {
    one_qubit: 0.1,
    two_qubit: 0.1,
};

/// Tolerance of `fragile-bell`, between its reference solution and its losing circuit.
const FRAGILE_BELL_TOLERANCE: f64 = 0.045;

/// Tolerance of `fragile-ghz`, between its reference solution and its losing circuit.
const FRAGILE_GHZ_TOLERANCE: f64 = 0.08;

/// `000` and `111` at ½ each on three qubits.
fn ghz_target() -> Vec<f64> {
    let mut target = vec![0.0; 8];
    target[0] = 0.5;
    target[7] = 0.5;
    target
}

/// H on qubit 0, then CX(0, 1) and CX(1, 2).
fn ghz_solution() -> Vec<Placement> {
    vec![
        Placement::single(0, Gate::H, 0),
        Placement::two_qubit(1, Gate::CX, 0, 1),
        Placement::two_qubit(2, Gate::CX, 1, 2),
    ]
}

/// One single-qubit gate per column on qubit 0, in order.
fn in_columns(gates: &[Gate]) -> Vec<Placement> {
    gates
        .iter()
        .enumerate()
        .map(|(column, &gate)| Placement::single(column, gate, 0))
        .collect()
}
