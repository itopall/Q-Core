//! Circuit IR: the instruction-set contract every Q-Core frontend compiles to.
//!
//! Qubit `q` is bit `q` of a basis-state index (little-endian, Qiskit ordering).

use std::fmt;

/// Index of a qubit inside a circuit.
pub type Qubit = usize;
/// Index of a classical bit inside a circuit.
pub type Clbit = usize;

/// Single-qubit gates. Angles are in radians and follow Qiskit conventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    I,
    X,
    Y,
    Z,
    H,
    S,
    Sdg,
    T,
    Tdg,
    /// `exp(-i θ X / 2)`
    Rx(f64),
    /// `exp(-i θ Y / 2)`
    Ry(f64),
    /// `exp(-i θ Z / 2)`
    Rz(f64),
    /// `diag(1, e^{iλ})`
    Phase(f64),
}

/// One instruction of a circuit.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Gate {
        gate: Gate,
        target: Qubit,
    },
    Cx {
        control: Qubit,
        target: Qubit,
    },
    Cz {
        a: Qubit,
        b: Qubit,
    },
    Swap {
        a: Qubit,
        b: Qubit,
    },
    /// Multiplies the amplitude by `e^{iλ}` when every listed qubit is 1.
    /// Symmetric in its qubits: one qubit is `Phase`, two are `CPhase`, `λ = π` is a multi-controlled Z.
    Mcp {
        qubits: Vec<Qubit>,
        lambda: f64,
    },
    Measure {
        qubit: Qubit,
        clbit: Clbit,
    },
    Reset {
        qubit: Qubit,
    },
    Barrier,
}

impl Op {
    /// Qubits this operation acts on.
    pub fn qubits(&self) -> Vec<Qubit> {
        match *self {
            Op::Mcp { ref qubits, .. } => qubits.clone(),
            Op::Gate { target, .. } => vec![target],
            Op::Cx { control, target } => vec![control, target],
            Op::Cz { a, b } | Op::Swap { a, b } => vec![a, b],
            Op::Measure { qubit, .. } | Op::Reset { qubit } => vec![qubit],
            Op::Barrier => Vec::new(),
        }
    }

    /// True for operations that are not unitary (measure, reset).
    pub fn is_non_unitary(&self) -> bool {
        matches!(self, Op::Measure { .. } | Op::Reset { .. })
    }
}

/// Errors raised while building a circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrError {
    QubitOutOfRange { qubit: Qubit, num_qubits: usize },
    ClbitOutOfRange { clbit: Clbit, num_clbits: usize },
    DuplicateQubit { qubit: Qubit },
    NonFiniteAngle,
    EmptyQubitList,
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrError::QubitOutOfRange { qubit, num_qubits } => {
                write!(f, "qubit {qubit} out of range for {num_qubits} qubits")
            }
            IrError::ClbitOutOfRange { clbit, num_clbits } => {
                write!(f, "clbit {clbit} out of range for {num_clbits} clbits")
            }
            IrError::DuplicateQubit { qubit } => {
                write!(f, "qubit {qubit} used twice in one operation")
            }
            IrError::NonFiniteAngle => write!(f, "gate angle must be finite"),
            IrError::EmptyQubitList => write!(f, "operation needs at least one qubit"),
        }
    }
}

impl std::error::Error for IrError {}

/// A validated sequence of operations on `num_qubits` qubits and `num_clbits` classical bits.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    num_qubits: usize,
    num_clbits: usize,
    ops: Vec<Op>,
}

impl Circuit {
    pub fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            num_qubits,
            num_clbits,
            ops: Vec::new(),
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn num_clbits(&self) -> usize {
        self.num_clbits
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// True when the circuit contains a measurement or reset.
    pub fn has_non_unitary(&self) -> bool {
        self.ops.iter().any(Op::is_non_unitary)
    }

    /// Validates `op` against this circuit's sizes, then appends it.
    pub fn push(&mut self, op: Op) -> Result<&mut Self, IrError> {
        let qubits = op.qubits();
        for (i, &q) in qubits.iter().enumerate() {
            if q >= self.num_qubits {
                return Err(IrError::QubitOutOfRange {
                    qubit: q,
                    num_qubits: self.num_qubits,
                });
            }
            if qubits[..i].contains(&q) {
                return Err(IrError::DuplicateQubit { qubit: q });
            }
        }
        match op {
            Op::Mcp { ref qubits, .. } if qubits.is_empty() => return Err(IrError::EmptyQubitList),
            Op::Mcp { lambda, .. } if !lambda.is_finite() => return Err(IrError::NonFiniteAngle),
            Op::Measure { clbit, .. } if clbit >= self.num_clbits => {
                return Err(IrError::ClbitOutOfRange {
                    clbit,
                    num_clbits: self.num_clbits,
                });
            }
            Op::Gate {
                gate: Gate::Rx(t) | Gate::Ry(t) | Gate::Rz(t) | Gate::Phase(t),
                ..
            } if !t.is_finite() => return Err(IrError::NonFiniteAngle),
            _ => {}
        }
        self.ops.push(op);
        Ok(self)
    }

    pub fn gate(&mut self, gate: Gate, target: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Gate { gate, target })
    }

    pub fn x(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::X, q)
    }

    pub fn y(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Y, q)
    }

    pub fn z(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Z, q)
    }

    pub fn h(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::H, q)
    }

    pub fn s(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::S, q)
    }

    pub fn t(&mut self, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::T, q)
    }

    pub fn rx(&mut self, theta: f64, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Rx(theta), q)
    }

    pub fn ry(&mut self, theta: f64, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Ry(theta), q)
    }

    pub fn rz(&mut self, theta: f64, q: Qubit) -> Result<&mut Self, IrError> {
        self.gate(Gate::Rz(theta), q)
    }

    pub fn cx(&mut self, control: Qubit, target: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Cx { control, target })
    }

    pub fn cz(&mut self, a: Qubit, b: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Cz { a, b })
    }

    pub fn swap(&mut self, a: Qubit, b: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Swap { a, b })
    }

    /// Controlled phase `diag(1, 1, 1, e^{iλ})` on `a`, `b`.
    pub fn cp(&mut self, lambda: f64, a: Qubit, b: Qubit) -> Result<&mut Self, IrError> {
        self.mcp(lambda, &[a, b])
    }

    /// Phase `e^{iλ}` on the state where all `qubits` are 1.
    pub fn mcp(&mut self, lambda: f64, qubits: &[Qubit]) -> Result<&mut Self, IrError> {
        self.push(Op::Mcp {
            qubits: qubits.to_vec(),
            lambda,
        })
    }

    /// Multi-controlled Z: flips the sign of the state where all `qubits` are 1.
    pub fn mcz(&mut self, qubits: &[Qubit]) -> Result<&mut Self, IrError> {
        self.mcp(std::f64::consts::PI, qubits)
    }

    pub fn measure(&mut self, qubit: Qubit, clbit: Clbit) -> Result<&mut Self, IrError> {
        self.push(Op::Measure { qubit, clbit })
    }

    pub fn reset(&mut self, qubit: Qubit) -> Result<&mut Self, IrError> {
        self.push(Op::Reset { qubit })
    }

    pub fn barrier(&mut self) -> Result<&mut Self, IrError> {
        self.push(Op::Barrier)
    }

    /// Measures qubit `i` into clbit `i` for every qubit.
    pub fn measure_all(&mut self) -> Result<&mut Self, IrError> {
        for q in 0..self.num_qubits {
            self.measure(q, q)?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_chains_and_records_ops() {
        let mut c = Circuit::new(2, 2);
        c.h(0).unwrap().cx(0, 1).unwrap().measure_all().unwrap();
        assert_eq!(c.ops().len(), 4);
        assert!(c.has_non_unitary());
    }

    #[test]
    fn rejects_out_of_range_qubit() {
        let mut c = Circuit::new(2, 0);
        assert_eq!(
            c.x(2).unwrap_err(),
            IrError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            }
        );
        assert!(c.ops().is_empty());
    }

    #[test]
    fn rejects_out_of_range_clbit() {
        let mut c = Circuit::new(1, 0);
        assert!(matches!(
            c.measure(0, 0),
            Err(IrError::ClbitOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_qubit() {
        let mut c = Circuit::new(2, 0);
        assert_eq!(
            c.cx(1, 1).unwrap_err(),
            IrError::DuplicateQubit { qubit: 1 }
        );
    }

    #[test]
    fn rejects_non_finite_angle() {
        let mut c = Circuit::new(1, 0);
        assert_eq!(c.rz(f64::NAN, 0).unwrap_err(), IrError::NonFiniteAngle);
    }

    #[test]
    fn mcp_validation() {
        let mut c = Circuit::new(3, 0);
        assert_eq!(c.mcz(&[]).unwrap_err(), IrError::EmptyQubitList);
        assert_eq!(
            c.mcz(&[0, 2, 0]).unwrap_err(),
            IrError::DuplicateQubit { qubit: 0 }
        );
        assert_eq!(
            c.cp(f64::INFINITY, 0, 1).unwrap_err(),
            IrError::NonFiniteAngle
        );
        assert!(c.mcz(&[0, 1, 2]).is_ok());
        assert_eq!(c.ops()[0].qubits(), vec![0, 1, 2]);
    }

    #[test]
    fn measure_all_needs_enough_clbits() {
        let mut c = Circuit::new(2, 1);
        assert!(c.measure_all().is_err());
    }
}
