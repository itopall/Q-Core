//! What a game does with the qubits of a [`Session`]: sets and reads odds, links two
//! things, turns one thing only where others are 1, and reads links and waves
//! (`docs/game-session.md`). The Godot, C and
//! WebAssembly bindings call these functions, so they give the same results.
//!
//! Reading takes no draw and does not collapse the state. Like every peek it runs the
//! gates that wait in the session, which can change later amplitudes by rounding.

use std::fmt;

use num_complex::Complex64;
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
    /// A reading that is only defined on a pure state got a mixed one.
    NeedsPureState,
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
            RegisterError::NeedsPureState => write!(
                f,
                "a mixed state hides how much of its uncertainty is entanglement: use a pure session"
            ),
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

/// How entangled `a` and `b` are with each other, from `0` (not at all) to `1` (fully, as in
/// a Bell pair): the concurrence of their two-qubit state (Wootters 1998), with every other
/// qubit traced out.
///
/// Unlike [`correlation`], it does not depend on the basis: two qubits that agree in one
/// basis by chance give `0`, and a Bell pair gives `1` however it is turned. It counts only
/// what the two share with each other: in `(|000⟩ + |111⟩)/√2` each pair gives `0`, since
/// the third qubit holds the link; [`entanglement_with_rest`] sees it. On a mixed state it
/// is the entanglement that survives the noise. Nothing is drawn and nothing collapses.
pub fn entanglement(session: &mut Session, a: usize, b: usize) -> Result<f64, RegisterError> {
    check(session, &[a, b])?;
    let rho = reduced_pair(session, a, b)?;
    Ok(concurrence(&rho))
}

/// How entangled `qubit` is with all the other qubits together, from `0` to `1`: the
/// concurrence `2·√det ρ` of its own state, which is `1` when its odds alone are 50 % but
/// the whole is certain. Defined on a pure state only, since on a mixed state noise and
/// entanglement look alike ([`RegisterError::NeedsPureState`]).
pub fn entanglement_with_rest(session: &mut Session, qubit: usize) -> Result<f64, RegisterError> {
    check(session, &[qubit])?;
    let psi = match session.amplitudes() {
        Ok(psi) => psi,
        Err(SimError::MixedState) => return Err(RegisterError::NeedsPureState),
        Err(e) => return Err(e.into()),
    };
    // ρ = [[p0, c], [c*, p1]]; det ρ = p0·p1 − |c|².
    let (mut p0, mut p1, mut c) = (0.0, 0.0, Complex64::new(0.0, 0.0));
    for (k, amp) in psi.iter().enumerate() {
        if k >> qubit & 1 == 0 {
            let partner = psi[k | 1 << qubit];
            p0 += amp.norm_sqr();
            p1 += partner.norm_sqr();
            c += amp * partner.conj();
        }
    }
    let det = (p0 * p1 - c.norm_sqr()).max(0.0);
    Ok((2.0 * det.sqrt()).clamp(0.0, 1.0))
}

/// The 4×4 state of `a` and `b`, index `bit_a + 2·bit_b`, row-major.
fn reduced_pair(
    session: &mut Session,
    a: usize,
    b: usize,
) -> Result<[Complex64; 16], RegisterError> {
    let zero = Complex64::new(0.0, 0.0);
    let mut rho = [zero; 16];
    let index = |k: usize| (k >> a & 1) | (k >> b & 1) << 1;
    let pair = 1 << a | 1 << b;
    match session.amplitudes() {
        Ok(psi) => {
            for k in 0..psi.len() {
                if k & pair != 0 {
                    continue;
                }
                // The four states that differ from `k` only on `a` and `b`.
                let ks = [k, k | 1 << a, k | 1 << b, k | pair];
                for &r in &ks {
                    for &c in &ks {
                        rho[4 * index(r) + index(c)] += psi[r] * psi[c].conj();
                    }
                }
            }
        }
        Err(SimError::MixedState) => {
            let dim = 1usize << session.num_qubits();
            let m = session.density_matrix()?;
            for rest in (0..dim).filter(|k| k & pair == 0) {
                let ks = [rest, rest | 1 << a, rest | 1 << b, rest | pair];
                for &r in &ks {
                    for &c in &ks {
                        rho[4 * index(r) + index(c)] += m[r * dim + c];
                    }
                }
            }
        }
        Err(e) => return Err(e.into()),
    }
    Ok(rho)
}

/// Wootters' concurrence of a two-qubit density matrix: `max(0, s₁ − s₂ − s₃ − s₄)` with `sᵢ`
/// the square roots, largest first, of the eigenvalues of `√ρ ρ̃ √ρ`, where `ρ̃` is
/// `(Y⊗Y) ρ* (Y⊗Y)`.
fn concurrence(rho: &[Complex64; 16]) -> f64 {
    let (values, vectors) = hermitian_eigen(rho);
    let mut root = [Complex64::new(0.0, 0.0); 16];
    for r in 0..4 {
        for c in 0..4 {
            root[4 * r + c] = (0..4)
                .map(|k| vectors[4 * r + k] * values[k].max(0.0).sqrt() * vectors[4 * c + k].conj())
                .sum();
        }
    }
    // Y⊗Y has ±1 on the anti-diagonal: −1 at (0, 3) and (3, 0), +1 at (1, 2) and (2, 1).
    let sign = [-1.0, 1.0, 1.0, -1.0];
    let mut tilde = [Complex64::new(0.0, 0.0); 16];
    for r in 0..4 {
        for c in 0..4 {
            tilde[4 * r + c] = rho[4 * (3 - r) + (3 - c)].conj() * sign[r] * sign[c];
        }
    }
    let m = mul(&mul(&root, &tilde), &root);
    let (mut s, _) = hermitian_eigen(&m);
    for v in &mut s {
        *v = v.max(0.0).sqrt();
    }
    s.sort_by(|x, y| y.total_cmp(x));
    (s[0] - s[1] - s[2] - s[3]).clamp(0.0, 1.0)
}

fn mul(x: &[Complex64; 16], y: &[Complex64; 16]) -> [Complex64; 16] {
    let mut out = [Complex64::new(0.0, 0.0); 16];
    for r in 0..4 {
        for c in 0..4 {
            out[4 * r + c] = (0..4).map(|k| x[4 * r + k] * y[4 * k + c]).sum();
        }
    }
    out
}

/// Eigenvalues and eigenvectors (columns of the row-major result) of a 4×4 Hermitian matrix,
/// by cyclic complex Jacobi rotations.
fn hermitian_eigen(m: &[Complex64; 16]) -> ([f64; 4], [Complex64; 16]) {
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    // Symmetrize against rounding, so that the rotations see an exactly Hermitian matrix.
    let mut a = [zero; 16];
    for r in 0..4 {
        for c in 0..4 {
            a[4 * r + c] = (m[4 * r + c] + m[4 * c + r].conj()) * 0.5;
        }
    }
    let mut v = [zero; 16];
    for i in 0..4 {
        v[5 * i] = one;
    }
    for _ in 0..50 {
        let off: f64 = (0..4)
            .flat_map(|r| (0..4).filter(move |&c| c != r).map(move |c| (r, c)))
            .map(|(r, c)| a[4 * r + c].norm_sqr())
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                let apq = a[4 * p + q];
                let size = apq.norm();
                if size < 1e-300 {
                    continue;
                }
                // J = [[c, −s·e^{iφ}], [s·e^{−iφ}, c]] on (p, q) zeroes a_pq.
                let phase = apq / size;
                let tau = (a[5 * q].re - a[5 * p].re) / (2.0 * size);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let cos = 1.0 / (1.0 + t * t).sqrt();
                let sin = t * cos;
                let (jpp, jpq, jqp, jqq) = (
                    Complex64::new(cos, 0.0),
                    phase * sin,
                    -phase.conj() * sin,
                    Complex64::new(cos, 0.0),
                );
                // A ← J† A J, V ← V J.
                for k in 0..4 {
                    let (akp, akq) = (a[4 * k + p], a[4 * k + q]);
                    a[4 * k + p] = akp * jpp + akq * jqp;
                    a[4 * k + q] = akp * jpq + akq * jqq;
                    let (vkp, vkq) = (v[4 * k + p], v[4 * k + q]);
                    v[4 * k + p] = vkp * jpp + vkq * jqp;
                    v[4 * k + q] = vkp * jpq + vkq * jqq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[4 * p + k], a[4 * q + k]);
                    a[4 * p + k] = jpp.conj() * apk + jqp.conj() * aqk;
                    a[4 * q + k] = jpq.conj() * apk + jqq.conj() * aqk;
                }
            }
        }
    }
    ([a[0].re, a[5].re, a[10].re, a[15].re], v)
}
