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
    /// A Trotter circuit needs at least one step.
    ZeroSteps,
    /// A Suzuki order is odd, below 4 or above [`crate::trotter::MAX_SUZUKI_ORDER`].
    InvalidTrotterOrder {
        order: usize,
    },
    /// A register or list has the wrong length: the qubits given for an observable, or
    /// the circuits given for the powers of a phase estimation.
    RegisterMismatch {
        expected: usize,
        got: usize,
    },
    /// Op `index` of a circuit to control has no controlled form: a measurement, a reset
    /// or control flow.
    NotControllable {
        index: usize,
    },
    Ir(IrError),
    /// The modulus is below 3 or at least `2^32`.
    InvalidModulus {
        n: u64,
    },
    /// The base is outside `1 < a < n` (a multiplier needs `1 ≤ c < n`).
    InvalidBase {
        a: u64,
        n: u64,
    },
    /// The base shares a factor with the modulus.
    NotCoprime {
        a: u64,
        n: u64,
    },
    /// Simon's problem needs a non-zero secret (a one-to-one function is not its promise).
    ZeroSecret,
    /// `mlae` was given no counts.
    EmptyData,
    /// A `mlae` count has zero shots.
    ZeroShots,
    /// A `mlae` count has more good outcomes than shots.
    HitsExceedShots {
        k: usize,
        shots: u64,
        hits: u64,
    },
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
            AlgoError::ZeroSteps => write!(f, "a Trotter circuit needs at least one step"),
            AlgoError::InvalidTrotterOrder { order } => write!(
                f,
                "Suzuki order {order} must be even and between 4 and {}",
                crate::trotter::MAX_SUZUKI_ORDER
            ),
            AlgoError::RegisterMismatch { expected, got } => {
                write!(f, "expected {expected} entries, got {got}")
            }
            AlgoError::NotControllable { index } => write!(
                f,
                "op {index} is a measurement, a reset or control flow and has no controlled form"
            ),
            AlgoError::Ir(e) => write!(f, "{e}"),
            AlgoError::InvalidModulus { n } => {
                write!(f, "modulus {n} must be at least 3 and below 2^32")
            }
            AlgoError::InvalidBase { a, n } => {
                write!(f, "base {a} is out of range for modulus {n}")
            }
            AlgoError::NotCoprime { a, n } => {
                write!(f, "base {a} is not coprime to modulus {n}")
            }
            AlgoError::ZeroSecret => write!(f, "Simon's secret must be non-zero"),
            AlgoError::EmptyData => write!(f, "maximum-likelihood estimation needs counts"),
            AlgoError::ZeroShots => write!(f, "a count with zero shots carries no information"),
            AlgoError::HitsExceedShots { k, shots, hits } => {
                write!(f, "power {k}: {hits} good outcomes in {shots} shots")
            }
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
