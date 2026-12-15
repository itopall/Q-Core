//! Plain-Rust wrappers around `qcore-rt` and `qcore-game` with no Godot types.
//!
//! Splitting simulation and puzzle logic into this module lets `cargo test`
//! verify bit-for-bit parity with `qcore_rt::Session` and full puzzle coverage
//! without a Godot editor or runtime.

use qcore_game::{evaluate, levels, Board, GameError, Gate, Level, Placement};
use qcore_ir::Circuit;
use qcore_rt::Session;
use qcore_sim::SimError;

pub use qcore_game::Evaluation;

/// Converts a GDScript signed 64-bit integer seed into a Q-Core `u64` seed by
/// preserving its exact bit pattern.
pub const fn seed_from_i64(seed: i64) -> u64 {
    seed as u64
}

/// Godot-free wrapper over [`qcore_rt::Session`] exposing the puzzle gate set
/// and single-session operations with `String` errors.
#[derive(Clone, Debug)]
pub struct SessionCore {
    inner: Session,
}

impl SessionCore {
    /// Creates a new state-vector session in `|0...0⟩` on `num_qubits` qubits
    /// with the given RNG `seed`.
    pub fn new(num_qubits: usize, seed: u64) -> Result<Self, String> {
        let inner = Session::new(num_qubits, seed).map_err(|e: SimError| e.to_string())?;
        Ok(Self { inner })
    }

    /// Number of qubits in this session.
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies one gate from the puzzle gate set (`H`, `X`, `Z`, `S`, `T`,
    /// `CX`, `CZ`) to `qubits`.
    pub fn apply_gate(&mut self, name: &str, qubits: &[usize]) -> Result<(), String> {
        let gate: Gate = name.parse().map_err(|e: GameError| e.to_string())?;
        let expected = gate.arity();
        if qubits.len() != expected {
            return Err(format!(
                "gate {gate} expects {expected} qubit(s), got {}",
                qubits.len()
            ));
        }

        let mut circuit = Circuit::new(self.inner.num_qubits(), 0);
        match gate {
            Gate::H => {
                circuit.h(qubits[0]).map_err(|e| e.to_string())?;
            }
            Gate::X => {
                circuit.x(qubits[0]).map_err(|e| e.to_string())?;
            }
            Gate::Z => {
                circuit.z(qubits[0]).map_err(|e| e.to_string())?;
            }
            Gate::S => {
                circuit.s(qubits[0]).map_err(|e| e.to_string())?;
            }
            Gate::T => {
                circuit.t(qubits[0]).map_err(|e| e.to_string())?;
            }
            Gate::CX => {
                circuit
                    .cx(qubits[0], qubits[1])
                    .map_err(|e| e.to_string())?;
            }
            Gate::CZ => {
                circuit
                    .cz(qubits[0], qubits[1])
                    .map_err(|e| e.to_string())?;
            }
        }

        self.inner
            .apply(&circuit)
            .map_err(|e: SimError| e.to_string())?;
        Ok(())
    }

    /// Measures `qubit` in the computational basis, collapsing the state.
    pub fn measure(&mut self, qubit: usize) -> Result<bool, String> {
        self.inner
            .measure(qubit)
            .map_err(|e: SimError| e.to_string())
    }

    /// Resets `qubit` to `|0⟩`.
    pub fn reset(&mut self, qubit: usize) -> Result<(), String> {
        self.inner.reset(qubit).map_err(|e: SimError| e.to_string())
    }

    /// Exact probability of each computational basis state (qubit `q` is bit
    /// `q` of the index), without collapsing the state.
    pub fn probabilities(&mut self) -> Result<Vec<f64>, String> {
        self.inner
            .probabilities()
            .map_err(|e: SimError| e.to_string())
    }

    /// Exact probability that measuring `qubit` yields `1`, without collapsing
    /// the state.
    pub fn probability(&mut self, qubit: usize) -> Result<f64, String> {
        self.inner
            .probability(qubit)
            .map_err(|e: SimError| e.to_string())
    }

    /// State amplitudes as interleaved `(re, im)` pairs, indexed with qubit
    /// `q` as bit `q`, without collapsing the state.
    pub fn amplitudes(&mut self) -> Result<Vec<f64>, String> {
        let amps = self
            .inner
            .amplitudes()
            .map_err(|e: SimError| e.to_string())?;
        let mut flat = Vec::with_capacity(amps.len() * 2);
        for a in amps {
            flat.push(a.re);
            flat.push(a.im);
        }
        Ok(flat)
    }
}

/// Metadata describing the currently loaded puzzle level.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelInfo {
    /// Zero-based index of this level in the built-in level list.
    pub index: usize,
    /// Stable machine identifier (e.g., `"flip"`).
    pub id: String,
    /// Human-readable level name (e.g., `"Flip"`).
    pub name: String,
    /// Number of qubits on the board.
    pub num_qubits: usize,
    /// Number of columns on the board.
    pub num_columns: usize,
    /// Maximum number of gates the player may place.
    pub gate_budget: usize,
    /// Canonical names of the gates allowed in this level.
    pub allowed_gates: Vec<String>,
    /// Target probability distribution indexed with qubit `q` as bit `q`.
    pub target: Vec<f64>,
    /// Maximum allowed absolute difference from `target` to solve the level.
    pub tolerance: f64,
}

/// Godot-free wrapper over `qcore_game` managing the built-in puzzle levels
/// and the player's current board.
#[derive(Clone, Debug)]
pub struct PuzzleCore {
    levels: Vec<Level>,
    current_index: usize,
    board: Board,
}

impl PuzzleCore {
    /// Creates a new puzzle controller initialized on the first built-in level.
    pub fn new() -> Self {
        let built_in = levels();
        let board =
            Board::for_level(&built_in[0]).expect("built-in level 0 has valid board dimensions");
        Self {
            levels: built_in,
            current_index: 0,
            board,
        }
    }

    /// Number of built-in levels.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Loads level `index` with a fresh empty board.
    ///
    /// On error, the currently loaded level and board remain unchanged.
    pub fn load_level(&mut self, index: usize) -> Result<(), String> {
        let level = self.levels.get(index).ok_or_else(|| {
            format!(
                "level index {index} out of range (0..{})",
                self.levels.len()
            )
        })?;
        let board = Board::for_level(level).map_err(|e| e.to_string())?;
        self.current_index = index;
        self.board = board;
        Ok(())
    }

    /// Returns metadata for the currently loaded level.
    pub fn level_info(&self) -> LevelInfo {
        let level = &self.levels[self.current_index];
        LevelInfo {
            index: self.current_index,
            id: level.id.clone(),
            name: level.name.clone(),
            num_qubits: level.num_qubits,
            num_columns: level.num_columns,
            gate_budget: level.gate_budget,
            allowed_gates: level
                .allowed_gates
                .iter()
                .map(|g| g.as_str().to_owned())
                .collect(),
            target: level.target.clone(),
            tolerance: level.tolerance,
        }
    }

    /// Places a gate named `gate_name` at `(column, qubit)`, with an optional
    /// `partner` qubit for two-qubit gates (`CX`, `CZ`).
    pub fn place(
        &mut self,
        column: usize,
        qubit: usize,
        gate_name: &str,
        partner: Option<usize>,
    ) -> Result<(), String> {
        let gate: Gate = gate_name.parse().map_err(|e: GameError| e.to_string())?;
        let placement = Placement {
            column,
            gate,
            qubit,
            partner,
        };
        self.board.place(placement).map_err(|e| e.to_string())
    }

    /// Clears the slot at `(column, qubit)`. If it holds either end of a
    /// two-qubit gate, both ends are cleared.
    pub fn clear(&mut self, column: usize, qubit: usize) -> Result<(), String> {
        self.board.clear(column, qubit).map_err(|e| e.to_string())
    }

    /// Evaluates the current board against the loaded level using exact
    /// state-vector probabilities.
    pub fn evaluate(&self) -> Result<Evaluation, String> {
        evaluate(&self.board, &self.levels[self.current_index]).map_err(|e| e.to_string())
    }

    /// Runs the placed circuit on a fresh session seeded with `seed`, measures
    /// every qubit in ascending order (`0..num_qubits`), and returns the
    /// outcome index (qubit `q` is bit `q`).
    pub fn measure(&self, seed: u64) -> Result<usize, String> {
        let circuit = self.board.to_circuit().map_err(|e| e.to_string())?;
        let num_qubits = self.board.num_qubits();
        let mut session = Session::new(num_qubits, seed).map_err(|e: SimError| e.to_string())?;
        session
            .apply(&circuit)
            .map_err(|e: SimError| e.to_string())?;
        let mut outcome = 0usize;
        for q in 0..num_qubits {
            if session.measure(q).map_err(|e: SimError| e.to_string())? {
                outcome |= 1usize << q;
            }
        }
        Ok(outcome)
    }
}

impl Default for PuzzleCore {
    fn default() -> Self {
        Self::new()
    }
}
