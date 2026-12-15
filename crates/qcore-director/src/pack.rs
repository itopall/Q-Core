//! Correlated multi-enemy pack circuits, distributions and decisions.

use std::f64::consts::PI;

use qcore_ir::Circuit;
use qcore_rt::Session;

use crate::intent::{append_intent_ops, Disposition, Event, Intent, INTENT_QUBITS};
use crate::{stream_seed, DirectorError};

/// Maximum number of enemies in a single correlated pack (8 qubits total).
pub const MAX_PACK_MEMBERS: usize = 4;

fn validate_pack_inputs(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    strength: f64,
) -> Result<(), DirectorError> {
    if dispositions.len() != events.len() {
        return Err(DirectorError::PackLengthMismatch {
            dispositions: dispositions.len(),
            events: events.len(),
        });
    }
    if dispositions.is_empty() {
        return Err(DirectorError::EmptyPack);
    }
    if dispositions.len() > MAX_PACK_MEMBERS {
        return Err(DirectorError::TooManyPackMembers {
            len: dispositions.len(),
            max: MAX_PACK_MEMBERS,
        });
    }
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(DirectorError::InvalidStrength { value: strength });
    }
    Ok(())
}

/// Builds a `2 * members`-qubit circuit for a correlated pack of `1..=MAX_PACK_MEMBERS`
/// enemies.
///
/// Member `i` occupies qubits `2*i` and `2*i + 1`. Each member prepares its
/// disposition and applies its events; then for each follower `j >= 1` and each
/// intent bit `b` in `0..2`, a controlled `Ry(strength * pi)` rotates follower
/// qubit `2*j + b` when leader qubit `b` (member `0`) is `|1⟩`, decomposed as
/// `Ry(theta/2), CX(control, target), Ry(-theta/2), CX(control, target)`.
pub fn pack_circuit(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    strength: f64,
) -> Result<Circuit, DirectorError> {
    validate_pack_inputs(dispositions, events, strength)?;

    let members = dispositions.len();
    let mut circuit = Circuit::new(INTENT_QUBITS * members, 0);

    for (member, (disposition, member_events)) in dispositions.iter().zip(events).enumerate() {
        append_intent_ops(
            &mut circuit,
            INTENT_QUBITS * member,
            disposition,
            member_events,
        )?;
    }

    let theta = strength * PI;
    if theta != 0.0 {
        let half = 0.5 * theta;
        for follower in 1..members {
            for bit in 0..INTENT_QUBITS {
                let control = bit;
                let target = INTENT_QUBITS * follower + bit;
                circuit.ry(half, target)?;
                circuit.cx(control, target)?;
                circuit.ry(-half, target)?;
                circuit.cx(control, target)?;
            }
        }
    }

    Ok(circuit)
}

/// Computes the exact joint probability distribution over `4^members` pack
/// outcomes, with member `i`'s two intent bits at positions `2*i..2*i + 2` of
/// the outcome index.
pub fn pack_distribution(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    strength: f64,
) -> Result<Vec<f64>, DirectorError> {
    let circuit = pack_circuit(dispositions, events, strength)?;
    let mut session = Session::new(circuit.num_qubits(), 0)?;
    session.apply(&circuit)?;
    Ok(session.probabilities()?)
}

/// Purely samples one [`Intent`] per pack member on a shared [`Session`] seeded
/// with `stream_seed(run_seed, &format!("{key}#{counter}"))`.
///
/// Measures qubits in ascending order `0..2*members` and returns one intent per
/// member.
pub fn decide_pack(
    run_seed: u64,
    key: &str,
    counter: u64,
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    strength: f64,
) -> Result<Vec<Intent>, DirectorError> {
    let circuit = pack_circuit(dispositions, events, strength)?;
    let seed = stream_seed(run_seed, &format!("{key}#{counter}"));
    let mut session = Session::new(circuit.num_qubits(), seed)?;
    session.apply(&circuit)?;

    let mut intents = Vec::with_capacity(dispositions.len());
    for member in 0..dispositions.len() {
        let base = INTENT_QUBITS * member;
        let bit0 = usize::from(session.measure(base)?);
        let bit1 = usize::from(session.measure(base + 1)?);
        let index = bit0 | (bit1 << 1);
        intents.push(
            Intent::from_index(index)
                .expect("two measured bits always yield an intent index in 0..4"),
        );
    }

    Ok(intents)
}
