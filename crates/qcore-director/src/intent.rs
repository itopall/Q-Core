//! Enemy intent distributions, commuting `Ry` events and single-enemy decisions.

use std::fmt;
use std::str::FromStr;

use qcore_ir::{Circuit, Qubit};
use qcore_rt::Session;

use crate::prep::{append_distribution, prepare_distribution, validate_weights};
use crate::{stream_seed, DirectorError};

/// Number of qubits used to encode one enemy's [`Intent`].
pub const INTENT_QUBITS: usize = 2;

/// Largest accepted [`Event`] magnitude.
pub const MAX_EVENT_MAGNITUDE: f64 = 4.0;

/// Default base intent weights (`Patrol`, `Chase`, `Flee`, `Ambush`).
const DEFAULT_DISPOSITION_WEIGHTS: [f64; 4] = [0.55, 0.15, 0.15, 0.15];

/// High-level intent chosen for an enemy.
///
/// Outcome indices follow Q-Core's little-endian ordering (`bit0 | (bit1 << 1)`),
/// where qubit `0` is the low bit and qubit `1` is the high bit:
/// `Patrol = |00⟩ (0)`, `Chase = |01⟩ (1)`, `Flee = |10⟩ (2)`, `Ambush = |11⟩ (3)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Intent {
    Patrol = 0,
    Chase = 1,
    Flee = 2,
    Ambush = 3,
}

impl Intent {
    /// Returns the basis-state index in `0..4` for this intent.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a basis-state index in `0..4` into an [`Intent`], or `None` if out of range.
    pub const fn from_index(index: usize) -> Option<Intent> {
        match index {
            0 => Some(Intent::Patrol),
            1 => Some(Intent::Chase),
            2 => Some(Intent::Flee),
            3 => Some(Intent::Ambush),
            _ => None,
        }
    }

    /// Returns the canonical string name of this intent.
    pub const fn as_str(self) -> &'static str {
        match self {
            Intent::Patrol => "Patrol",
            Intent::Chase => "Chase",
            Intent::Flee => "Flee",
            Intent::Ambush => "Ambush",
        }
    }
}

impl fmt::Display for Intent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Intent {
    type Err = DirectorError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Patrol" => Ok(Intent::Patrol),
            "Chase" => Ok(Intent::Chase),
            "Flee" => Ok(Intent::Flee),
            "Ambush" => Ok(Intent::Ambush),
            _ => Err(DirectorError::UnknownIntent { name: s.to_owned() }),
        }
    }
}

/// Game events that rotate an enemy's intent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EventKind {
    NoiseHeard,
    PlayerNear,
    Damaged,
    AllyDown,
    PlayerGone,
}

impl EventKind {
    /// Returns the canonical string name of this event kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            EventKind::NoiseHeard => "NoiseHeard",
            EventKind::PlayerNear => "PlayerNear",
            EventKind::Damaged => "Damaged",
            EventKind::AllyDown => "AllyDown",
            EventKind::PlayerGone => "PlayerGone",
        }
    }
}

impl fmt::Display for EventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EventKind {
    type Err = DirectorError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "NoiseHeard" => Ok(EventKind::NoiseHeard),
            "PlayerNear" => Ok(EventKind::PlayerNear),
            "Damaged" => Ok(EventKind::Damaged),
            "AllyDown" => Ok(EventKind::AllyDown),
            "PlayerGone" => Ok(EventKind::PlayerGone),
            _ => Err(DirectorError::UnknownEventKind { name: s.to_owned() }),
        }
    }
}

/// A single event applied to an enemy's intent state.
///
/// `magnitude` must be finite and within `0.0..=MAX_EVENT_MAGNITUDE` (`0.0..=4.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    pub magnitude: f64,
}

impl Event {
    /// Constructs a validated [`Event`], rejecting non-finite magnitudes or
    /// magnitudes outside `0.0..=MAX_EVENT_MAGNITUDE`.
    pub fn new(kind: EventKind, magnitude: f64) -> Result<Self, DirectorError> {
        validate_magnitude(magnitude)?;
        Ok(Event { kind, magnitude })
    }
}

fn validate_magnitude(magnitude: f64) -> Result<(), DirectorError> {
    if !magnitude.is_finite() || !(0.0..=MAX_EVENT_MAGNITUDE).contains(&magnitude) {
        return Err(DirectorError::InvalidMagnitude { value: magnitude });
    }
    Ok(())
}

/// Returns the `(intent_qubit, angle_per_unit_magnitude)` `Ry` rotation table for `kind`.
///
/// Every event uses only single-qubit `Ry` rotations on qubits `0` and `1`, so
/// all events commute and `PlayerGone` is the exact inverse of `PlayerNear`.
pub fn event_pattern(kind: EventKind) -> &'static [(Qubit, f64)] {
    const NOISE_HEARD: &[(Qubit, f64)] = &[(0, 0.45), (1, 0.25)];
    const PLAYER_NEAR: &[(Qubit, f64)] = &[(0, 0.90), (1, -0.35)];
    const DAMAGED: &[(Qubit, f64)] = &[(0, -0.50), (1, 0.90)];
    const ALLY_DOWN: &[(Qubit, f64)] = &[(1, 0.75)];
    const PLAYER_GONE: &[(Qubit, f64)] = &[(0, -0.90), (1, 0.35)];

    match kind {
        EventKind::NoiseHeard => NOISE_HEARD,
        EventKind::PlayerNear => PLAYER_NEAR,
        EventKind::Damaged => DAMAGED,
        EventKind::AllyDown => ALLY_DOWN,
        EventKind::PlayerGone => PLAYER_GONE,
    }
}

/// Base intent weights `[Patrol, Chase, Flee, Ambush]` for an enemy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disposition {
    weights: [f64; 4],
}

impl Disposition {
    /// Builds a validated disposition with non-negative finite weights that are
    /// not all zero.
    pub fn new(weights: [f64; 4]) -> Result<Self, DirectorError> {
        let _ = validate_weights(&weights)?;
        Ok(Disposition { weights })
    }

    /// Returns the four base weights `[Patrol, Chase, Flee, Ambush]`.
    pub fn weights(&self) -> &[f64; 4] {
        &self.weights
    }
}

impl Default for Disposition {
    fn default() -> Self {
        Disposition {
            weights: DEFAULT_DISPOSITION_WEIGHTS,
        }
    }
}

/// Appends the 2-qubit intent preparation and event rotations for `disposition`
/// and `events` onto `circuit` starting at qubit `offset`.
pub(crate) fn append_intent_ops(
    circuit: &mut Circuit,
    offset: Qubit,
    disposition: &Disposition,
    events: &[Event],
) -> Result<(), DirectorError> {
    for event in events {
        validate_magnitude(event.magnitude)?;
    }

    append_distribution(circuit, offset, &disposition.weights)?;

    for event in events {
        for &(qubit, angle) in event_pattern(event.kind) {
            circuit.ry(angle * event.magnitude, offset + qubit)?;
        }
    }

    Ok(())
}

/// Builds the 2-qubit circuit preparing `disposition` followed by `events` in order.
pub fn intent_circuit(
    disposition: &Disposition,
    events: &[Event],
) -> Result<Circuit, DirectorError> {
    let mut circuit = Circuit::new(INTENT_QUBITS, 0);
    append_intent_ops(&mut circuit, 0, disposition, events)?;
    Ok(circuit)
}

/// Computes the exact intent probability distribution `[Patrol, Chase, Flee, Ambush]`
/// for `disposition` after applying `events`.
pub fn intent_distribution(
    disposition: &Disposition,
    events: &[Event],
) -> Result<[f64; 4], DirectorError> {
    let circuit = intent_circuit(disposition, events)?;
    let mut session = Session::new(INTENT_QUBITS, 0)?;
    session.apply(&circuit)?;
    let probs = session.probabilities()?;
    Ok(probs
        .try_into()
        .expect("a 2-qubit session always returns 4 outcome probabilities"))
}

/// Purely samples one [`Intent`] for stream `(run_seed, key, counter)`.
///
/// Builds a fresh 2-qubit [`Session`] seeded with `stream_seed(run_seed, &format!("{key}#{counter}"))`,
/// applies [`intent_circuit`], measures qubit `0` then qubit `1`, and decodes
/// `bit0 | (bit1 << 1)`.
pub fn decide_intent(
    run_seed: u64,
    key: &str,
    counter: u64,
    disposition: &Disposition,
    events: &[Event],
) -> Result<Intent, DirectorError> {
    let circuit = intent_circuit(disposition, events)?;
    sample_intent(run_seed, key, counter, &circuit)
}

/// Runs a 2-qubit intent `circuit` on a [`Session`] seeded with the stream seed
/// of `(run_seed, key, counter)`, measures qubit `0` then qubit `1` and decodes
/// `bit0 | (bit1 << 1)`.
fn sample_intent(
    run_seed: u64,
    key: &str,
    counter: u64,
    circuit: &Circuit,
) -> Result<Intent, DirectorError> {
    let seed = stream_seed(run_seed, &format!("{key}#{counter}"));
    let mut session = Session::new(INTENT_QUBITS, seed)?;
    session.apply(circuit)?;
    let bit0 = usize::from(session.measure(0)?);
    let bit1 = usize::from(session.measure(1)?);
    let index = bit0 | (bit1 << 1);
    Ok(Intent::from_index(index).expect("two measured bits always yield an intent index in 0..4"))
}

/// Validates a decoherence strength: finite and within `0.0..=1.0`.
pub(crate) fn validate_decoherence(decoherence: f64) -> Result<(), DirectorError> {
    if !decoherence.is_finite() || !(0.0..=1.0).contains(&decoherence) {
        return Err(DirectorError::InvalidDecoherence { value: decoherence });
    }
    Ok(())
}

/// Mixes `probs` with the uniform distribution: `(1 - d) * probs + d / 4`, the
/// measured distribution of a two-qubit depolarizing channel of strength `d`.
pub(crate) fn decohere(probs: &[f64; 4], decoherence: f64) -> [f64; 4] {
    probs.map(|p| (1.0 - decoherence) * p + 0.25 * decoherence)
}

/// Computes the intent distribution `[Patrol, Chase, Flee, Ambush]` after a
/// two-qubit depolarizing channel of strength `decoherence`:
/// `Q = (1 - d) * P + d / 4`, where `P` is [`intent_distribution`].
///
/// At `decoherence == 0.0` this is [`intent_distribution`] itself, bit for
/// bit. Returns [`DirectorError::InvalidDecoherence`] for a strength that is
/// not finite or outside `0.0..=1.0`.
pub fn intent_distribution_with_decoherence(
    disposition: &Disposition,
    events: &[Event],
    decoherence: f64,
) -> Result<[f64; 4], DirectorError> {
    validate_decoherence(decoherence)?;
    let probs = intent_distribution(disposition, events)?;
    if decoherence == 0.0 {
        return Ok(probs);
    }
    Ok(decohere(&probs, decoherence))
}

/// Builds the 2-qubit circuit whose measured distribution is
/// [`intent_distribution_with_decoherence`].
///
/// At `decoherence == 0.0` this is [`intent_circuit`] itself, op for op. Above
/// `0.0` it is [`prepare_distribution`] of the decohered distribution
/// `Q = (1 - d) * P + d / 4`: measuring it has the statistics of the
/// depolarizing channel applied to the intent state, without a density matrix.
pub fn intent_circuit_with_decoherence(
    disposition: &Disposition,
    events: &[Event],
    decoherence: f64,
) -> Result<Circuit, DirectorError> {
    validate_decoherence(decoherence)?;
    if decoherence == 0.0 {
        return intent_circuit(disposition, events);
    }
    let mixed = intent_distribution_with_decoherence(disposition, events, decoherence)?;
    prepare_distribution(&mixed)
}

/// Samples one [`Intent`] like [`decide_intent`], after a two-qubit
/// depolarizing channel of strength `decoherence` on the intent register.
///
/// Runs [`intent_circuit_with_decoherence`] on a 2-qubit [`Session`] with the
/// same stream seed as [`decide_intent`] and measures qubit `0` then qubit `1`:
/// the same seed and the same two draws, only the prepared state differs. At
/// `decoherence == 0.0` the circuit is [`intent_circuit`], so every decision
/// per seed is unchanged.
pub fn decide_intent_with_decoherence(
    run_seed: u64,
    key: &str,
    counter: u64,
    disposition: &Disposition,
    events: &[Event],
    decoherence: f64,
) -> Result<Intent, DirectorError> {
    let circuit = intent_circuit_with_decoherence(disposition, events, decoherence)?;
    sample_intent(run_seed, key, counter, &circuit)
}
