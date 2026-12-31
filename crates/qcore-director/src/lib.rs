//! Quantum director for games: keyed seed streams, state preparation, enemy
//! intent and packs, world model and loot, and the stateful [`Director`] with a
//! versioned replay log. [`register`] holds what a game does with the qubits of a
//! session of its own.
//!
//! Outcome indices follow Q-Core's little-endian convention: qubit `q` is bit
//! `q` of the basis-state index. All randomness is derived through
//! [`qcore_sim::SeededRng`], and every operation returns errors instead of
//! panicking.

mod director;
mod intent;
mod log;
mod loot;
mod pack;
mod prep;
pub mod register;
mod seed;
mod world;

pub use director::Director;
pub use intent::{
    decide_intent, decide_intent_with_decoherence, event_pattern, intent_circuit,
    intent_circuit_with_decoherence, intent_distribution, intent_distribution_with_decoherence,
    Disposition, Event, EventKind, Intent, INTENT_QUBITS, MAX_EVENT_MAGNITUDE,
};
pub use log::{ReplayError, ReplayReport};
pub use loot::{
    loot_circuit, loot_distribution, luck_with_world, roll_loot, LootItem, LootTable, LOOT_ANGLE,
};
pub use pack::{
    decide_pack, decide_pack_with_decoherence, pack_circuit, pack_distribution,
    pack_distribution_with_decoherence, MAX_PACK_MEMBERS,
};
pub use prep::{distribution_qubits, prepare_distribution, MAX_DISTRIBUTION_QUBITS};
pub use seed::stream_seed;
pub use world::{
    generate_world, strength_for, world_circuit, world_distribution, Factor, Link, World,
    WorldSpec, MAX_WORLD_FACTORS,
};

use std::fmt;

use qcore_ir::IrError;
use qcore_sim::SimError;

/// Errors raised by director state preparation, circuit construction and execution.
#[derive(Clone, Debug, PartialEq)]
pub enum DirectorError {
    /// No weights were supplied to [`prepare_distribution`].
    EmptyWeights,
    /// More than `2^MAX_DISTRIBUTION_QUBITS` weights were supplied.
    TooManyWeights { len: usize, max: usize },
    /// A weight was negative or not finite (`NaN`, `±inf`).
    InvalidWeight { index: usize, value: f64 },
    /// All supplied weights were zero, leaving no valid probability distribution.
    ZeroTotalWeight,
    /// An event name did not match any [`EventKind`] variant.
    UnknownEventKind { name: String },
    /// An intent name did not match any [`Intent`] variant.
    UnknownIntent { name: String },
    /// A director stream key or world factor name was empty or contained
    /// forbidden characters.
    InvalidKey { key: String },
    /// A key's decision counter reached `u64::MAX` and could not be incremented.
    CounterOverflow { key: String },
    /// An event magnitude was non-finite or outside `0.0..=MAX_EVENT_MAGNITUDE`.
    InvalidMagnitude { value: f64 },
    /// A pack coupling strength was non-finite or outside `0.0..=1.0`.
    InvalidStrength { value: f64 },
    /// A decoherence strength was non-finite or outside `0.0..=1.0`.
    InvalidDecoherence { value: f64 },
    /// A pack was constructed with zero members.
    EmptyPack,
    /// A pack exceeded [`MAX_PACK_MEMBERS`].
    TooManyPackMembers { len: usize, max: usize },
    /// Pack `dispositions` and `events` slices had different lengths.
    PackLengthMismatch { dispositions: usize, events: usize },
    /// Pack `dispositions` and `decoherences` slices had different lengths.
    DecoherenceLengthMismatch {
        dispositions: usize,
        decoherences: usize,
    },
    /// A world specification was constructed with zero factors.
    EmptyWorld,
    /// A world specification exceeded [`MAX_WORLD_FACTORS`].
    TooManyFactors { len: usize, max: usize },
    /// A world factor had an empty name.
    EmptyFactorName { index: usize },
    /// Two world factors shared the same name.
    DuplicateFactorName { name: String },
    /// A factor prior probability was non-finite or outside `0.0..=1.0`.
    InvalidPrior { value: f64 },
    /// A world link referenced a factor index outside `0..len`.
    LinkIndexOutOfRange {
        link: usize,
        index: usize,
        len: usize,
    },
    /// A world link connected a factor to itself (`from == to`).
    SelfLink { link: usize, factor: usize },
    /// A world link strength was non-finite or outside `-1.0..=1.0`.
    InvalidLinkStrength { value: f64 },
    /// A requested world factor name was not present in the [`World`].
    UnknownFactor { name: String },
    /// A conditional probability passed to [`strength_for`] was non-finite or outside `0.0..=1.0`.
    UnreachableConditionalProbability { value: f64 },
    /// A loot table size was not a power of two in `2..=16`.
    InvalidLootTableSize { len: usize },
    /// A luck value was non-finite or outside `-1.0..=1.0` (or a luck bonus was non-finite).
    InvalidLuck { value: f64 },
    /// Error returned by `qcore-ir` while building a circuit.
    Ir(IrError),
    /// Error returned by `qcore-sim` while simulating a circuit.
    Sim(SimError),
}

impl fmt::Display for DirectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirectorError::EmptyWeights => write!(f, "weights must not be empty"),
            DirectorError::TooManyWeights { len, max } => {
                write!(f, "got {len} weights, at most {max} are supported")
            }
            DirectorError::InvalidWeight { index, value } => {
                write!(
                    f,
                    "weight at index {index} must be finite and non-negative, got {value}"
                )
            }
            DirectorError::ZeroTotalWeight => {
                write!(f, "at least one weight must be positive")
            }
            DirectorError::UnknownEventKind { name } => {
                write!(f, "unknown event kind {name:?}")
            }
            DirectorError::UnknownIntent { name } => {
                write!(f, "unknown intent {name:?}")
            }
            DirectorError::InvalidKey { key } => {
                write!(f, "invalid key {key:?}")
            }
            DirectorError::CounterOverflow { key } => {
                write!(f, "decision counter overflow for key {key:?}")
            }
            DirectorError::InvalidMagnitude { value } => {
                write!(
                    f,
                    "event magnitude must be finite and in 0.0..={MAX_EVENT_MAGNITUDE}, got {value}"
                )
            }
            DirectorError::InvalidStrength { value } => {
                write!(
                    f,
                    "pack coupling strength must be finite and in 0.0..=1.0, got {value}"
                )
            }
            DirectorError::InvalidDecoherence { value } => {
                write!(
                    f,
                    "decoherence strength must be finite and in 0.0..=1.0, got {value}"
                )
            }
            DirectorError::EmptyPack => write!(f, "pack must have at least one member"),
            DirectorError::TooManyPackMembers { len, max } => {
                write!(f, "got {len} pack members, at most {max} are supported")
            }
            DirectorError::PackLengthMismatch {
                dispositions,
                events,
            } => {
                write!(
                    f,
                    "pack dispositions length ({dispositions}) does not match events length ({events})"
                )
            }
            DirectorError::DecoherenceLengthMismatch {
                dispositions,
                decoherences,
            } => {
                write!(
                    f,
                    "pack dispositions length ({dispositions}) does not match decoherences length ({decoherences})"
                )
            }
            DirectorError::EmptyWorld => write!(f, "world must have at least one factor"),
            DirectorError::TooManyFactors { len, max } => {
                write!(f, "got {len} world factors, at most {max} are supported")
            }
            DirectorError::EmptyFactorName { index } => {
                write!(f, "world factor name at index {index} must not be empty")
            }
            DirectorError::DuplicateFactorName { name } => {
                write!(f, "duplicate world factor name {name:?}")
            }
            DirectorError::InvalidPrior { value } => {
                write!(
                    f,
                    "factor prior must be finite and in 0.0..=1.0, got {value}"
                )
            }
            DirectorError::LinkIndexOutOfRange { link, index, len } => {
                write!(
                    f,
                    "world link {link} references factor index {index}, out of range for {len} factors"
                )
            }
            DirectorError::SelfLink { link, factor } => {
                write!(
                    f,
                    "world link {link} cannot connect factor {factor} to itself"
                )
            }
            DirectorError::InvalidLinkStrength { value } => {
                write!(
                    f,
                    "world link strength must be finite and in -1.0..=1.0, got {value}"
                )
            }
            DirectorError::UnknownFactor { name } => {
                write!(f, "unknown world factor {name:?}")
            }
            DirectorError::UnreachableConditionalProbability { value } => {
                write!(
                    f,
                    "conditional probability must be finite and in 0.0..=1.0, got {value}"
                )
            }
            DirectorError::InvalidLootTableSize { len } => {
                write!(
                    f,
                    "loot table size must be a power of two in 2..=16, got {len}"
                )
            }
            DirectorError::InvalidLuck { value } => {
                write!(f, "luck must be finite and in -1.0..=1.0, got {value}")
            }
            DirectorError::Ir(err) => write!(f, "circuit error: {err}"),
            DirectorError::Sim(err) => write!(f, "simulation error: {err}"),
        }
    }
}

impl std::error::Error for DirectorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DirectorError::Ir(err) => Some(err),
            DirectorError::Sim(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IrError> for DirectorError {
    fn from(err: IrError) -> Self {
        DirectorError::Ir(err)
    }
}

impl From<SimError> for DirectorError {
    fn from(err: SimError) -> Self {
        DirectorError::Sim(err)
    }
}
