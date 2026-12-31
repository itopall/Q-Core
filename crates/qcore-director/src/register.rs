//! What a game does with the qubits of a [`Session`]: sets and reads odds, links two
//! things, turns one thing only where others are 1, and reads links and waves
//! (`docs/game-session.md`). The Godot, C and
//! WebAssembly bindings call these functions, so they give the same results.
//!
//! Reading takes no draw and does not collapse the state. Like every peek it runs the
//! gates that wait in the session, which can change later amplitudes by rounding.

use std::fmt;

use qcore_ir::Circuit;
use qcore_rt::Session;
use qcore_sim::SimError;

use crate::{distribution_qubits, prepare_distribution, DirectorError};

/// Largest probability of `1` at which [`prepare`] and [`link`] take a qubit to be in
/// `|0⟩`, and smallest variance factor `p·(1 − p)` at which [`correlation`] takes an
/// outcome to be uncertain.
const CERTAIN: f64 = 1e-12;

/// Largest density-matrix session the bindings make: 16 MiB. The kernel's own limit of 14
/// qubits needs 4 GiB.
pub const MAX_MIXED_QUBITS: usize = 10;

/// Why a call on a session's qubits was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum RegisterError {
    /// The list of qubits is empty.
    NoQubits,
    /// A qubit the session does not have.
    QubitOutOfRange { qubit: usize, num_qubits: usize },
    /// A qubit named more than once.
    RepeatedQubit { qubit: usize },
    /// A qubit that must be in `|0⟩` is not.
    QubitInUse { qubit: usize, probability: f64 },
    /// More weights than the qubits have outcomes.
    TooFewQubits {
        weights: usize,
        needed: usize,
        given: usize,
    },
    /// An agreement outside `0.0..=1.0`, or not a number.
    InvalidAgreement { value: f64 },
    /// An angle that is not a finite number.
    InvalidAngle { value: f64 },
    /// The weights give no odds.
    Weights(DirectorError),
    /// The session refused the call.
    Sim(SimError),
}

impl fmt::Display for RegisterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegisterError::NoQubits => write!(f, "at least one qubit is needed"),
            RegisterError::QubitOutOfRange { qubit, num_qubits } => write!(
                f,
                "qubit {qubit} is out of range for {num_qubits} qubit(s)"
            ),
            RegisterError::RepeatedQubit { qubit } => write!(f, "qubit {qubit} is listed twice"),
            RegisterError::QubitInUse { qubit, probability } => write!(
                f,
                "qubit {qubit} is not in |0⟩ (its probability of 1 is {probability}): reset it first"
            ),
            RegisterError::TooFewQubits {
                weights,
                needed,
                given,
            } => write!(f, "{weights} weights need {needed} qubit(s), got {given}"),
            RegisterError::InvalidAgreement { value } => {
                write!(f, "agreement must be in [0, 1], got {value}")
            }
            RegisterError::InvalidAngle { value } => {
                write!(f, "angle must be a finite number, got {value}")
            }
            RegisterError::Weights(e) => e.fmt(f),
            RegisterError::Sim(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for RegisterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RegisterError::Weights(e) => Some(e),
            RegisterError::Sim(e) => Some(e),
            _ => None,
        }
    }
}

impl From<SimError> for RegisterError {
    fn from(e: SimError) -> Self {
        RegisterError::Sim(e)
    }
}

/// Checks that every qubit in `qubits` is in range and listed at most once.
fn check(session: &Session, qubits: &[usize]) -> Result<(), RegisterError> {
    let num_qubits = session.num_qubits();
    for (i, &qubit) in qubits.iter().enumerate() {
        if qubit >= num_qubits {
            return Err(RegisterError::QubitOutOfRange { qubit, num_qubits });
        }
        if qubits[..i].contains(&qubit) {
            return Err(RegisterError::RepeatedQubit { qubit });
        }
    }
    Ok(())
}

/// Checks that `qubit` is in `|0⟩`.
fn check_unused(session: &mut Session, qubit: usize) -> Result<(), RegisterError> {
    let probability = session.probability(qubit)?;
    if probability > CERTAIN {
        return Err(RegisterError::QubitInUse { qubit, probability });
    }
    Ok(())
}

/// Gives `qubits`, which must be in `|0⟩`, the odds `weights[i] / sum(weights)` for
/// outcome `i`, where bit `j` of `i` is `qubits[j]`. Weights left out are zero.
///
/// On an error the odds of every outcome stay as they were.
pub fn prepare(
    session: &mut Session,
    qubits: &[usize],
    weights: &[f64],
) -> Result<(), RegisterError> {
    check(session, qubits)?;
    let circuit = prepare_distribution(weights).map_err(RegisterError::Weights)?;
    let needed = distribution_qubits(weights.len());
    if needed > qubits.len() {
        return Err(RegisterError::TooFewQubits {
            weights: weights.len(),
            needed,
            given: qubits.len(),
        });
    }
    for &qubit in qubits {
        check_unused(session, qubit)?;
    }
    session.apply_on(&circuit, &qubits[..needed])?;
    Ok(())
}

/// Exact probabilities of the `2^k` outcomes on `qubits`: entry `i` is the probability of
/// outcome `i`, where bit `j` of `i` is `qubits[j]`, as in [`prepare`].
pub fn odds(session: &mut Session, qubits: &[usize]) -> Result<Vec<f64>, RegisterError> {
    if qubits.is_empty() {
        return Err(RegisterError::NoQubits);
    }
    check(session, qubits)?;
    let mut out = vec![0.0; 1 << qubits.len()];
    for (basis, p) in session.probabilities()?.into_iter().enumerate() {
        let bits = qubits.iter().enumerate();
        let outcome = bits.fold(0, |i, (bit, &q)| i | ((basis >> q) & 1) << bit);
        out[outcome] += p;
    }
    Ok(out)
}

/// Correlation of the outcomes of measuring `a` and `b`: `1` if they always agree, `-1` if
/// they always differ, `0` if one tells nothing about the other or either is certain.
pub fn correlation(session: &mut Session, a: usize, b: usize) -> Result<f64, RegisterError> {
    check(session, &[a, b])?;
    let (pa, pb) = (session.probability(a)?, session.probability(b)?);
    let (va, vb) = (pa * (1.0 - pa), pb * (1.0 - pb));
    if va <= CERTAIN || vb <= CERTAIN {
        return Ok(0.0);
    }
    let zz = session.expectation_sparse(&[("ZZ", &[a, b], 1.0)])?;
    let covariance = zz - (1.0 - 2.0 * pa) * (1.0 - 2.0 * pb);
    Ok((covariance / (4.0 * (va * vb).sqrt())).clamp(-1.0, 1.0))
}

/// How the way in which `qubits[0]` is `1` stands to the way in which it is `0`:
/// `(⟨X…X⟩, ⟨YX…X⟩)` on `qubits`.
///
/// The length is how strongly the two ways interfere, from `0` to `1`, and the angle is
/// the phase of the `1` way ahead of the `0` way. Several qubits are read as one linked
/// thing whose two ways differ on every one of them. For a single qubit, `(1 + x) / 2` is
/// the probability of `0` after an `H`.
pub fn wave(session: &mut Session, qubits: &[usize]) -> Result<(f64, f64), RegisterError> {
    if qubits.is_empty() {
        return Err(RegisterError::NoQubits);
    }
    check(session, qubits)?;
    let along = "X".repeat(qubits.len());
    let across = format!("Y{}", &along[1..]);
    let mut read = |letters: &str| session.expectation_sparse(&[(letters, qubits, 1.0)]);
    Ok((read(&along)?, read(&across)?))
}

/// Links `b`, which must be in `|0⟩`, to `a`: measuring both gives the same outcome with
/// probability `agreement` in `[0, 1]`, whatever the odds of `a`, which stay. `1` links
/// them fully, `0` makes them always differ, and `0.5` leaves them unlinked.
///
/// `b` turns before the `CX`, not after it: turned afterwards, `b` would keep a full record
/// of `a` at every `agreement`, and `a` could no longer interfere.
///
/// On an error the odds of every outcome stay as they were.
pub fn link(
    session: &mut Session,
    a: usize,
    b: usize,
    agreement: f64,
) -> Result<(), RegisterError> {
    check(session, &[a, b])?;
    if !(0.0..=1.0).contains(&agreement) {
        return Err(RegisterError::InvalidAgreement { value: agreement });
    }
    check_unused(session, b)?;
    // cos² of half the angle is `agreement`; `atan2` keeps it accurate at both ends.
    let angle = 2.0 * (1.0 - agreement).sqrt().atan2(agreement.sqrt());
    let mut circuit = Circuit::new(session.num_qubits(), 0);
    circuit
        .ry(angle, b)
        .and_then(|c| c.cx(a, b))
        .expect("the qubits were checked above and the angle is finite");
    session.apply(&circuit)?;
    Ok(())
}

/// A turn about one axis, as `RX`, `RY`, `RZ` and `P` name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    X,
    Y,
    Z,
    /// The phase gate `P`: `diag(1, e^{iθ})`.
    Phase,
}

impl Rotation {
    /// The rotation `"RX"`, `"RY"`, `"RZ"` or `"P"` names, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "RX" => Some(Rotation::X),
            "RY" => Some(Rotation::Y),
            "RZ" => Some(Rotation::Z),
            "P" => Some(Rotation::Phase),
            _ => None,
        }
    }
}

/// Turns `target` by `angle` about `rotation`'s axis only where every qubit in
/// `controls` is `1`; elsewhere nothing changes. One control gives `CRX`, `CRY`, `CRZ` or
/// `CP`; `Phase` by `π` on two controls is `CCZ`, and between two `H` on the target a
/// Toffoli.
///
/// The circuit is exact. A controlled `RZ` is a multi-controlled phase on the controls
/// and the target with the half angle taken back on the controls, so that no relative
/// phase appears between the cases; `RX` and `RY` are that turn in another basis of
/// the target. No qubit needs to be in `|0⟩` and nothing is read, so a refused call
/// leaves the session as it was.
pub fn rotate_if(
    session: &mut Session,
    rotation: Rotation,
    controls: &[usize],
    target: usize,
    angle: f64,
) -> Result<(), RegisterError> {
    if controls.is_empty() {
        return Err(RegisterError::NoQubits);
    }
    let mut qubits = controls.to_vec();
    qubits.push(target);
    check(session, &qubits)?;
    if !angle.is_finite() {
        return Err(RegisterError::InvalidAngle { value: angle });
    }
    let mut circuit = Circuit::new(session.num_qubits(), 0);
    let built = (|| -> Result<(), qcore_ir::IrError> {
        let phase_on =
            |c: &mut Circuit, theta: f64, on: &[usize]| -> Result<(), qcore_ir::IrError> {
                match on {
                    [q] => c.p(theta, *q).map(|_| ()),
                    _ => c.mcp(theta, on).map(|_| ()),
                }
            };
        match rotation {
            Rotation::Phase => phase_on(&mut circuit, angle, &qubits)?,
            Rotation::X | Rotation::Y | Rotation::Z => {
                // RX = H·RZ·H and RY = (S·H)·RZ·(S·H)†: the same turn in another basis.
                match rotation {
                    Rotation::X => {
                        circuit.h(target)?;
                    }
                    Rotation::Y => {
                        circuit.gate(qcore_ir::Gate::Sdg, target)?;
                        circuit.h(target)?;
                    }
                    _ => {}
                }
                phase_on(&mut circuit, angle, &qubits)?;
                phase_on(&mut circuit, -angle / 2.0, controls)?;
                match rotation {
                    Rotation::X => {
                        circuit.h(target)?;
                    }
                    Rotation::Y => {
                        circuit.h(target)?;
                        circuit.s(target)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    })();
    built.expect("the qubits and the angle were checked above");
    session.apply(&circuit)?;
    Ok(())
}
