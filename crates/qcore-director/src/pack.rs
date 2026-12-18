//! Correlated multi-enemy pack circuits, distributions and decisions.

use qcore_ir::Circuit;
use qcore_rt::Session;

use crate::intent::{
    append_intent_ops, intent_distribution, intent_distribution_with_decoherence,
    validate_decoherence, Disposition, Event, Intent, INTENT_QUBITS,
};
use crate::prep::{append_distribution, apply_uc_ry};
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
/// Member `i` occupies qubits `2*i` and `2*i + 1`; member `0` is the leader.
/// The leader prepares its disposition and applies its events. Each follower
/// `j >= 1` copies the leader's intent with probability `strength` and
/// otherwise decides on its own: given the leader's intent `l`, the follower's
/// intent follows
///
/// `Q_j(f | l) = (1 - strength) * P_j(f) + strength * [f == l]`,
///
/// where `P_j` is [`intent_distribution`] of the follower's disposition and
/// events. Followers are independent of each other given the leader.
///
/// At `strength == 0.0` every member prepares its own disposition and applies
/// its events, with no gate between members. Above `0.0` each follower is
/// prepared by a two-qubit distribution preparation that is uniformly
/// controlled by the leader's qubits `0` and `1` (`Ry` and `CX` gates only), so
/// a follower's events enter through `P_j` rather than as `Ry` gates on its
/// qubits.
pub fn pack_circuit(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    strength: f64,
) -> Result<Circuit, DirectorError> {
    validate_pack_inputs(dispositions, events, strength)?;

    let members = dispositions.len();
    let mut circuit = Circuit::new(INTENT_QUBITS * members, 0);

    if strength == 0.0 {
        for (member, (disposition, member_events)) in dispositions.iter().zip(events).enumerate() {
            append_intent_ops(
                &mut circuit,
                INTENT_QUBITS * member,
                disposition,
                member_events,
            )?;
        }
        return Ok(circuit);
    }

    append_intent_ops(&mut circuit, 0, &dispositions[0], &events[0])?;
    for (member, (disposition, member_events)) in
        dispositions.iter().zip(events).enumerate().skip(1)
    {
        let own = intent_distribution(disposition, member_events)?;
        append_follower(
            &mut circuit,
            INTENT_QUBITS * member,
            &follower_branches(&own, strength),
        )?;
    }

    Ok(circuit)
}

/// Returns the follower's distribution given each leader intent `l`:
/// `(1 - strength) * own + strength * [f == l]`.
fn follower_branches(own: &[f64; 4], strength: f64) -> [[f64; 4]; 4] {
    std::array::from_fn(|leader| {
        std::array::from_fn(|f| {
            let copy = if f == leader { strength } else { 0.0 };
            (1.0 - strength) * own[f] + copy
        })
    })
}

/// Validates the per-member decoherence strengths of a pack and reports
/// whether any of them is above `0.0`.
fn validate_decoherences(
    dispositions: &[Disposition],
    decoherences: &[f64],
) -> Result<bool, DirectorError> {
    if decoherences.len() != dispositions.len() {
        return Err(DirectorError::DecoherenceLengthMismatch {
            dispositions: dispositions.len(),
            decoherences: decoherences.len(),
        });
    }
    for &d in decoherences {
        validate_decoherence(d)?;
    }
    Ok(decoherences.iter().any(|&d| d != 0.0))
}

/// Builds the pack circuit with each member's own decoherence strength.
///
/// When every strength is `0.0` this is [`pack_circuit`], op for op. Otherwise
/// every member is prepared from its decohered distribution `Q_j`: the leader
/// with a plain distribution preparation, a follower with the leader-controlled
/// preparation of the copying coupling over `Q_j` (or a plain preparation at
/// `strength == 0.0`).
fn pack_circuit_with_decoherence(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    decoherences: &[f64],
    strength: f64,
) -> Result<Circuit, DirectorError> {
    validate_pack_inputs(dispositions, events, strength)?;
    if !validate_decoherences(dispositions, decoherences)? {
        return pack_circuit(dispositions, events, strength);
    }

    let members = dispositions.len();
    let mut circuit = Circuit::new(INTENT_QUBITS * members, 0);
    for (member, ((disposition, member_events), &decoherence)) in dispositions
        .iter()
        .zip(events)
        .zip(decoherences)
        .enumerate()
    {
        let own = intent_distribution_with_decoherence(disposition, member_events, decoherence)?;
        let offset = INTENT_QUBITS * member;
        if member == 0 || strength == 0.0 {
            append_distribution(&mut circuit, offset, &own)?;
        } else {
            append_follower(&mut circuit, offset, &follower_branches(&own, strength))?;
        }
    }
    Ok(circuit)
}

/// Prepares `branches[l]` on the follower qubits `offset` (low bit) and
/// `offset + 1` (high bit) when the leader qubits `0` and `1` hold intent `l`.
///
/// Each branch is a probability vector over the four intents that sums to `1`.
/// The high bit is prepared first under the two leader controls, then the low
/// bit under the leader controls and the high bit; bit `j` of a uniformly
/// controlled angle index is the state of the `j`-th control.
fn append_follower(
    circuit: &mut Circuit,
    offset: usize,
    branches: &[[f64; 4]; 4],
) -> Result<(), DirectorError> {
    let angle = |p0: f64, p1: f64| {
        if p0 + p1 == 0.0 {
            0.0
        } else {
            2.0 * p1.sqrt().atan2(p0.sqrt())
        }
    };

    let high: Vec<f64> = branches
        .iter()
        .map(|q| angle(q[0] + q[1], q[2] + q[3]))
        .collect();
    apply_uc_ry(circuit, &[0, 1], offset + 1, &high)?;

    let mut low = Vec::with_capacity(8);
    for h in 0..2 {
        for q in branches {
            low.push(angle(q[2 * h], q[2 * h + 1]));
        }
    }
    apply_uc_ry(circuit, &[0, 1, offset + 1], offset, &low)?;
    Ok(())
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

/// Computes the exact joint pack distribution like [`pack_distribution`], with
/// a two-qubit depolarizing channel of strength `decoherences[i]` applied to
/// member `i`'s own intent distribution before the coupling.
///
/// The leader draws from its `Q_0 = (1 - d_0) * P_0 + d_0 / 4` and a follower
/// `j` from `(1 - strength) * Q_j + strength * [f == l]` given the leader's
/// intent `l`. When every strength is `0.0` the result is
/// [`pack_distribution`], bit for bit.
pub fn pack_distribution_with_decoherence(
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    decoherences: &[f64],
    strength: f64,
) -> Result<Vec<f64>, DirectorError> {
    let circuit = pack_circuit_with_decoherence(dispositions, events, decoherences, strength)?;
    let mut session = Session::new(circuit.num_qubits(), 0)?;
    session.apply(&circuit)?;
    Ok(session.probabilities()?)
}

/// Samples one [`Intent`] per pack member like [`decide_pack`], with member
/// `i`'s decoherence strength `decoherences[i]` applied to its own
/// distribution (see [`pack_distribution_with_decoherence`]).
///
/// Uses the same stream seed and the same measurement order as
/// [`decide_pack`]; when every strength is `0.0` it takes the same circuit, so
/// every decision per seed is unchanged.
pub fn decide_pack_with_decoherence(
    run_seed: u64,
    key: &str,
    counter: u64,
    dispositions: &[Disposition],
    events: &[Vec<Event>],
    decoherences: &[f64],
    strength: f64,
) -> Result<Vec<Intent>, DirectorError> {
    let circuit = pack_circuit_with_decoherence(dispositions, events, decoherences, strength)?;
    sample_pack(run_seed, key, counter, &circuit, dispositions.len())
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
    sample_pack(run_seed, key, counter, &circuit, dispositions.len())
}

/// Runs `circuit` on a [`Session`] seeded with the pack's stream seed and
/// measures qubits in ascending order, decoding one intent per member.
fn sample_pack(
    run_seed: u64,
    key: &str,
    counter: u64,
    circuit: &Circuit,
    members: usize,
) -> Result<Vec<Intent>, DirectorError> {
    let seed = stream_seed(run_seed, &format!("{key}#{counter}"));
    let mut session = Session::new(circuit.num_qubits(), seed)?;
    session.apply(circuit)?;

    let mut intents = Vec::with_capacity(members);
    for member in 0..members {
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
