use qcore_ir::IrError;
use std::fmt;

/// Errors raised while building an algorithm circuit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlgoError {
    /// The register size is 0 or larger than [`crate::MAX_MASK_QUBITS`].
    InvalidRegisterSize {
        n: usize,
    },
    /// A bitmask (secret, oracle mask or marked state) does not fit in `n` qubits.
    MaskOutOfRange {
        mask: u64,
        n: usize,
    },
    /// A balanced Deutsch–Jozsa oracle needs a non-zero mask.
    ZeroBalancedMask,
    /// Grover search needs at least one marked state.
    NoMarkedStates,
    /// Grover search got the same marked state twice (the oracle would cancel itself).
    DuplicateMarkedState {
        state: u64,
    },
    /// MaxCut needs at least one edge.
    NoEdges,
    /// An edge endpoint is out of range, or the edge is a self-loop.
    InvalidEdge {
        i: usize,
        j: usize,
    },
    NonFiniteWeight,
    /// QAOA needs at least one layer.
    ZeroReps,
    Ir(IrError),
}

impl fmt::Display for AlgoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AlgoError::InvalidRegisterSize { n } => write!(
                f,
                "register size {n} must be between 1 and {}",
                crate::MAX_MASK_QUBITS
            ),
            AlgoError::MaskOutOfRange { mask, n } => {
                write!(f, "mask {mask:#b} does not fit in {n} qubits")
            }
            AlgoError::ZeroBalancedMask => write!(f, "balanced oracle mask must be non-zero"),
            AlgoError::NoMarkedStates => write!(f, "Grover search needs a marked state"),
            AlgoError::DuplicateMarkedState { state } => {
                write!(f, "marked state {state:#b} listed twice")
            }
            AlgoError::NoEdges => write!(f, "MaxCut needs at least one edge"),
            AlgoError::InvalidEdge { i, j } => {
                write!(f, "edge ({i}, {j}) is out of range or a self-loop")
            }
            AlgoError::NonFiniteWeight => write!(f, "edge weight must be finite"),
            AlgoError::ZeroReps => write!(f, "QAOA needs at least one layer"),
            AlgoError::Ir(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AlgoError {}

impl From<IrError> for AlgoError {
    fn from(e: IrError) -> Self {
        AlgoError::Ir(e)
    }
}

/// Checks that `mask` fits in `n` qubits (`n <= 63`).
pub(crate) fn check_mask(mask: u64, n: usize) -> Result<(), AlgoError> {
    if mask >> n != 0 {
        return Err(AlgoError::MaskOutOfRange { mask, n });
    }
    Ok(())
}
