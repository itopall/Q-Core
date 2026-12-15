//! Puzzle gate set and string identifier parsing/formatting.

use std::fmt;
use std::str::FromStr;

use crate::GameError;

/// Gates available to puzzle levels.
///
/// Single-qubit gates are `H`, `X`, `Z`, `S`, `T`; two-qubit gates are `CX`, `CZ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gate {
    /// Hadamard gate.
    H,
    /// Pauli-X gate.
    X,
    /// Pauli-Z gate.
    Z,
    /// Phase (S) gate.
    S,
    /// T gate.
    T,
    /// Controlled-X (CNOT) gate.
    CX,
    /// Controlled-Z gate.
    CZ,
}

impl Gate {
    /// Every gate supported by the puzzle.
    pub const ALL: [Gate; 7] = [
        Gate::H,
        Gate::X,
        Gate::Z,
        Gate::S,
        Gate::T,
        Gate::CX,
        Gate::CZ,
    ];

    /// Canonical string identifier for this gate (`"H"`, `"CX"`, ...).
    pub const fn as_str(self) -> &'static str {
        match self {
            Gate::H => "H",
            Gate::X => "X",
            Gate::Z => "Z",
            Gate::S => "S",
            Gate::T => "T",
            Gate::CX => "CX",
            Gate::CZ => "CZ",
        }
    }

    /// Number of qubits this gate acts on (1 or 2).
    pub const fn arity(self) -> usize {
        match self {
            Gate::H | Gate::X | Gate::Z | Gate::S | Gate::T => 1,
            Gate::CX | Gate::CZ => 2,
        }
    }

    /// Returns `true` for two-qubit gates (`CX`, `CZ`).
    pub const fn is_two_qubit(self) -> bool {
        self.arity() == 2
    }
}

impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Gate {
    type Err = GameError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "H" => Ok(Gate::H),
            "X" => Ok(Gate::X),
            "Z" => Ok(Gate::Z),
            "S" => Ok(Gate::S),
            "T" => Ok(Gate::T),
            "CX" => Ok(Gate::CX),
            "CZ" => Ok(Gate::CZ),
            _ => Err(GameError::UnknownGate { id: s.to_owned() }),
        }
    }
}
