//! Puzzle board: grid of qubit slots across columns and conversion to [`Circuit`].

use qcore_ir::Circuit;

use crate::{GameError, Gate, Level};

/// Minimum number of qubits on a puzzle board.
pub const MIN_QUBITS: usize = 1;
/// Maximum number of qubits on a puzzle board.
pub const MAX_QUBITS: usize = 4;

/// A gate placement in a specific column of a [`Board`].
///
/// For single-qubit gates, `partner` is `None`. For two-qubit gates (`CX`, `CZ`),
/// `qubit` is the control (or first) qubit and `partner` is `Some(target)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    /// Column index (`0..num_columns`).
    pub column: usize,
    /// Gate to place.
    pub gate: Gate,
    /// Target qubit for single-qubit gates, or control/first qubit for two-qubit gates.
    pub qubit: usize,
    /// Partner (target/second) qubit for two-qubit gates, or `None` for single-qubit gates.
    pub partner: Option<usize>,
}

impl Placement {
    /// Creates a single-qubit placement in `column` on `qubit`.
    pub const fn single(column: usize, gate: Gate, qubit: usize) -> Self {
        Self {
            column,
            gate,
            qubit,
            partner: None,
        }
    }

    /// Creates a two-qubit placement in `column` with `control` (first qubit) and `target` (second qubit).
    pub const fn two_qubit(column: usize, gate: Gate, control: usize, target: usize) -> Self {
        Self {
            column,
            gate,
            qubit: control,
            partner: Some(target),
        }
    }
}

/// Content of a single `(column, qubit)` slot on a [`Board`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// A single-qubit gate acting on this qubit.
    Single(Gate),
    /// The control (or first) end of a two-qubit gate, with its partner qubit.
    TwoQubitPrimary { gate: Gate, partner: usize },
    /// The target (or second) end of a two-qubit gate, pointing to its primary qubit.
    TwoQubitPartner { gate: Gate, primary: usize },
}

/// A puzzle grid of `num_qubits` (`1..=4`) by `num_columns` slots.
///
/// Each slot holds at most one single-qubit gate or one end of a two-qubit gate.
/// Two-qubit gates occupy two distinct qubit slots in the same column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    num_qubits: usize,
    num_columns: usize,
    /// Column-major grid: `slots[column][qubit]`.
    slots: Vec<Vec<Option<Slot>>>,
    gate_count: usize,
    gate_budget: Option<usize>,
    allowed_gates: Vec<Gate>,
}

impl Board {
    /// Creates an empty board with `num_qubits` (`1..=4`) and `num_columns` (`>= 1`).
    ///
    /// All puzzle gates are allowed and there is no gate budget cap. Use
    /// [`Board::for_level`] to enforce a level's allowed gates and budget.
    pub fn new(num_qubits: usize, num_columns: usize) -> Result<Self, GameError> {
        if !(MIN_QUBITS..=MAX_QUBITS).contains(&num_qubits) {
            return Err(GameError::InvalidQubitCount { num_qubits });
        }
        if num_columns == 0 {
            return Err(GameError::InvalidColumnCount { num_columns });
        }
        Ok(Self {
            num_qubits,
            num_columns,
            slots: vec![vec![None; num_qubits]; num_columns],
            gate_count: 0,
            gate_budget: None,
            allowed_gates: Gate::ALL.to_vec(),
        })
    }

    /// Creates an empty board configured with the dimensions, allowed gates and
    /// gate budget of `level`.
    pub fn for_level(level: &Level) -> Result<Self, GameError> {
        let mut board = Self::new(level.num_qubits, level.num_columns)?;
        board.gate_budget = Some(level.gate_budget);
        board.allowed_gates = level.allowed_gates.clone();
        Ok(board)
    }

    /// Number of qubits on this board.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Number of columns on this board.
    pub fn num_columns(&self) -> usize {
        self.num_columns
    }

    /// Number of gates currently placed on this board.
    pub fn gate_count(&self) -> usize {
        self.gate_count
    }

    /// Gate budget enforced by this board, if any.
    pub fn gate_budget(&self) -> Option<usize> {
        self.gate_budget
    }

    /// Gates allowed on this board.
    pub fn allowed_gates(&self) -> &[Gate] {
        &self.allowed_gates
    }

    /// Returns the content of the slot at `(column, qubit)`.
    pub fn slot(&self, column: usize, qubit: usize) -> Result<Option<Slot>, GameError> {
        self.check_coords(column, qubit)?;
        Ok(self.slots[column][qubit])
    }

    /// Validates and places a gate on the board.
    ///
    /// On error, the board is left unchanged.
    pub fn place(&mut self, placement: Placement) -> Result<(), GameError> {
        self.check_coords(placement.column, placement.qubit)?;

        let expected = placement.gate.arity();
        let got = if placement.partner.is_some() { 2 } else { 1 };
        if expected != got {
            return Err(GameError::InvalidGateArity {
                gate: placement.gate,
                expected,
                got,
            });
        }

        if let Some(partner) = placement.partner {
            if partner >= self.num_qubits {
                return Err(GameError::QubitOutOfRange {
                    qubit: partner,
                    num_qubits: self.num_qubits,
                });
            }
            if partner == placement.qubit {
                return Err(GameError::DuplicateQubit {
                    qubit: placement.qubit,
                });
            }
        }

        if !self.allowed_gates.contains(&placement.gate) {
            return Err(GameError::GateNotAllowed {
                gate: placement.gate,
            });
        }

        if self.slots[placement.column][placement.qubit].is_some() {
            return Err(GameError::SlotOccupied {
                column: placement.column,
                qubit: placement.qubit,
            });
        }
        if let Some(partner) = placement.partner {
            if self.slots[placement.column][partner].is_some() {
                return Err(GameError::SlotOccupied {
                    column: placement.column,
                    qubit: partner,
                });
            }
        }

        if let Some(budget) = self.gate_budget {
            if self.gate_count >= budget {
                return Err(GameError::BudgetExceeded { budget });
            }
        }

        match placement.partner {
            None => {
                self.slots[placement.column][placement.qubit] = Some(Slot::Single(placement.gate));
            }
            Some(partner) => {
                self.slots[placement.column][placement.qubit] = Some(Slot::TwoQubitPrimary {
                    gate: placement.gate,
                    partner,
                });
                self.slots[placement.column][partner] = Some(Slot::TwoQubitPartner {
                    gate: placement.gate,
                    primary: placement.qubit,
                });
            }
        }
        self.gate_count += 1;
        Ok(())
    }

    /// Clears the slot at `(column, qubit)`.
    ///
    /// If the slot holds either end of a two-qubit gate, both ends are cleared.
    /// Clearing an already empty slot is a no-op.
    pub fn clear(&mut self, column: usize, qubit: usize) -> Result<(), GameError> {
        self.check_coords(column, qubit)?;
        let removed = self.slots[column][qubit].take();
        match removed {
            None => {}
            Some(Slot::Single(_)) => {
                self.gate_count -= 1;
            }
            Some(Slot::TwoQubitPrimary { partner, .. }) => {
                self.slots[column][partner] = None;
                self.gate_count -= 1;
            }
            Some(Slot::TwoQubitPartner { primary, .. }) => {
                self.slots[column][primary] = None;
                self.gate_count -= 1;
            }
        }
        Ok(())
    }

    /// Converts the board into a [`qcore_ir::Circuit`].
    ///
    /// Gates are emitted column by column (`0..num_columns`), and within each
    /// column in ascending qubit order (`0..num_qubits`). Each two-qubit gate is
    /// emitted once at its lower qubit index, preserving its `(control, target)`
    /// endpoints.
    pub fn to_circuit(&self) -> Result<Circuit, GameError> {
        let mut circuit = Circuit::new(self.num_qubits, 0);
        for column in &self.slots {
            for (q, slot) in column.iter().enumerate() {
                match *slot {
                    None => {}
                    Some(Slot::Single(gate)) => match gate {
                        Gate::H => {
                            circuit.h(q)?;
                        }
                        Gate::X => {
                            circuit.x(q)?;
                        }
                        Gate::Z => {
                            circuit.z(q)?;
                        }
                        Gate::S => {
                            circuit.s(q)?;
                        }
                        Gate::T => {
                            circuit.t(q)?;
                        }
                        Gate::CX | Gate::CZ => {
                            return Err(GameError::InvalidGateArity {
                                gate,
                                expected: 2,
                                got: 1,
                            });
                        }
                    },
                    Some(Slot::TwoQubitPrimary { gate, partner }) if q < partner => {
                        push_two_qubit(&mut circuit, gate, q, partner)?;
                    }
                    Some(Slot::TwoQubitPartner { gate, primary }) if q < primary => {
                        push_two_qubit(&mut circuit, gate, primary, q)?;
                    }
                    Some(Slot::TwoQubitPrimary { .. } | Slot::TwoQubitPartner { .. }) => {}
                }
            }
        }
        Ok(circuit)
    }

    fn check_coords(&self, column: usize, qubit: usize) -> Result<(), GameError> {
        if column >= self.num_columns {
            return Err(GameError::ColumnOutOfRange {
                column,
                num_columns: self.num_columns,
            });
        }
        if qubit >= self.num_qubits {
            return Err(GameError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits,
            });
        }
        Ok(())
    }
}

fn push_two_qubit(
    circuit: &mut Circuit,
    gate: Gate,
    control: usize,
    target: usize,
) -> Result<(), GameError> {
    match gate {
        Gate::CX => {
            circuit.cx(control, target)?;
            Ok(())
        }
        Gate::CZ => {
            circuit.cz(control, target)?;
            Ok(())
        }
        Gate::H | Gate::X | Gate::Z | Gate::S | Gate::T => Err(GameError::InvalidGateArity {
            gate,
            expected: 1,
            got: 2,
        }),
    }
}
